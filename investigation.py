"""Investigation loop: "Sherlock Holmes" mode on top of the verification pipeline (v2 extension).

STATUS: Prototype (unit-tested offline with the doubles in tests/fakes.py; not yet run live).

Input : an article's text OR a URL (see modules/article_fetcher.py).
Output: InvestigationResult = an ordinary schemas.FinalResult + per-round history, the assumption
        tree, 0-100 source scores and the article score (share of SUPPORTED claims vs 70%).

Round 1 is exactly the normal pipeline (pipeline.verify_claim): extract claims -> assumptions ->
queries -> retrieval -> ranking -> NLI -> reliability -> independence -> aggregation. Every later
round follows up the assumptions that are still UNVERIFIED:
  * new search queries from different angles (LLM suggestion, or deterministic templates), and
  * "sub-assumptions": if an unresolved assumption mixes several facts, it is split into narrower
    assumptions that are checked separately. The parent is struck/derived from its children
    (all children SUPPORTED -> SUPPORTED; any REFUTED -> REFUTED; otherwise UNVERIFIED).
New evidence is merged with the old (de-duplicated by URL) and EVERYTHING is re-evaluated with the
unchanged module functions and the unchanged Section 9 rules, so the loop can only add evidence,
never change how a verdict is decided. It stops when every assumption is settled, after
config.INVESTIGATION_MAX_ROUNDS, or when a round finds nothing new.

The article score is a separate, additional number: SUPPORTED claims / all claims. The article
passes at >= config.ARTICLE_PASS_THRESHOLD (70%) unless a claim is REFUTED (then it FAILS). It is a
share of claims, NOT a probability that the article is true; UNVERIFIED never means false.
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Any, Callable

import config
from modules import llm_client
from modules.aggregator import _combine, aggregate_claims, aggregate_evidence, generate_explanation
from modules.article_fetcher import resolve_input
from modules.assumptions import _norm, _opt, generate_assumptions, generate_queries, is_neutral
from modules.claim_extractor import extract_claims
from modules.news_sources import key_terms
from modules.nli_verifier import verify_with_nli
from modules.ranker import rank_evidence
from modules.reliability import detect_independence, score_sources
from modules.confidence import assumption_confidence
from modules.leakage import filter_leaked
from modules.retriever import merge_docs, retrieve_evidence
from modules.summarizer import build_digest
from modules.source_scoring import score_sources_0_100
from pipeline import _stage
from schemas import (
    AggregationConfig,
    Assumption,
    AssumptionVerdict,
    Claim,
    ClaimVerdict,
    EvidenceDoc,
    FinalResult,
    Query,
)
from schemas_ext import (
    ArticleScore,
    AssumptionNode,
    InvestigationResult,
    RoundSummary,
    to_dict,
)

logger = logging.getLogger(__name__)

FOLLOWUP_PROMPT = "followup_investigation.txt"
QUERY_KINDS = ("keyword", "natural", "official", "fact_check")
EventSink = Callable[[dict[str, Any]], None]


# --------------------------------------------------------------------------- #
# article score (pure)
# --------------------------------------------------------------------------- #
def compute_article_score(claim_verdicts: list[ClaimVerdict],
                          threshold: float | None = None) -> ArticleScore:
    """Share of SUPPORTED claims against the pass threshold (default config, 70%)."""
    threshold = config.ARTICLE_PASS_THRESHOLD if threshold is None else threshold
    total = len(claim_verdicts)
    supported = sum(1 for c in claim_verdicts if c.verdict == "SUPPORTED")
    refuted = sum(1 for c in claim_verdicts if c.verdict == "REFUTED")
    unverified = total - supported - refuted
    pct = round(100.0 * supported / total, 1) if total else 0.0
    need = round(threshold * 100, 1)
    if total == 0:
        status, reason = "NOT_VERIFIED", "No checkable factual claims were found in the input."
    elif refuted:
        status = "FAIL"
        reason = (f"{refuted} of {total} claim(s) are contradicted by the evidence, so the article "
                  f"fails even though {pct:g}% of its claims are supported.")
        if not supported:
            reason = f"{refuted} of {total} claim(s) are contradicted by the evidence."
    elif pct + 1e-9 >= need:
        status = "PASS"
        reason = (f"{pct:g}% of the claims are supported (at least {need:g}% needed) and none "
                  f"are refuted.")
    else:
        status = "NOT_VERIFIED"
        reason = (f"Only {pct:g}% of the claims are supported (at least {need:g}% needed). The "
                  f"other {unverified} claim(s) are unverified, which does not mean they "
                  f"are false.")
    return ArticleScore(total_claims=total, supported=supported, refuted=refuted,
                        unverified=unverified, supported_percent=pct, threshold_percent=need,
                        status=status, reason=reason)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# follow-up suggestions
# --------------------------------------------------------------------------- #
def _number_after(marker: str, ident: str) -> int:
    try:
        return int(ident.split(marker)[-1])
    except ValueError:
        return 0


def _next_query_id(assumption_id: str, queries: list[Query]) -> str:
    used = [_number_after(".q", q.query_id) for q in queries if q.assumption_id == assumption_id]
    return f"{assumption_id}.q{max(used, default=0) + 1}"


def _next_assumption_id(claim_id: str, assumptions: list[Assumption]) -> str:
    used = [_number_after(".a", a.assumption_id) for a in assumptions if a.claim_id == claim_id]
    return f"{claim_id}.a{max(used, default=0) + 1}"


def parse_followup(raw: str) -> tuple[list[tuple[str, str]], list[dict[str, Any]]] | None:
    """Reply -> (query (text, kind) pairs, sub-assumption dicts). None when unparseable."""
    data = llm_client.extract_json(raw)
    if not isinstance(data, dict):
        return None
    queries: list[tuple[str, str]] = []
    for item in data.get("queries") or []:
        if isinstance(item, str):
            queries.append((item, "keyword"))
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            kind = str(item.get("kind", "keyword")).strip().lower().replace(" ", "_")
            queries.append((item["text"], kind if kind in QUERY_KINDS else "keyword"))
    subs = [s for s in (data.get("sub_assumptions") or [])
            if isinstance(s, dict) and isinstance(s.get("text"), str)]
    return queries, subs


def fallback_followup_queries(a: Assumption) -> list[tuple[str, str]]:
    """Deterministic new angles when no LLM is available (text of the assumption only)."""
    text = a.text.rstrip(".! ")
    terms = key_terms(a.text)
    subject = " ".join(t for t in (a.entity, a.object, a.location) if t) or " ".join(terms[:3])
    return [
        ("keyword", " ".join(terms[:4])),
        ("natural", f"news about {text}"),
        ("official", f"{subject} press release official statement"),
        ("fact_check", f"{text} fact check"),
    ]


def build_followup_queries(pairs: list[tuple[str, str]], a: Assumption, previous: list[Query],
                           max_n: int) -> list[Query]:
    """Neutral, not-yet-used queries for `a`, with fresh IDs continuing the existing numbering."""
    seen = {_norm(q.text) for q in previous}
    fresh: list[Query] = []
    for text, kind in pairs:
        text = " ".join(text.split())
        key = _norm(text)
        if not key or key in seen or not is_neutral(text):
            continue
        seen.add(key)
        fresh.append(Query(query_id=_next_query_id(a.assumption_id, previous + fresh),
                           assumption_id=a.assumption_id, text=text,
                           kind=kind))  # type: ignore[arg-type]
        if len(fresh) >= max_n:
            break
    return fresh


def build_subassumptions(items: list[dict[str, Any]], parent: Assumption,
                         existing: list[Assumption], max_n: int) -> list[Assumption]:
    """Narrower standalone assumptions for `parent`; duplicates of anything existing are dropped."""
    seen = {_norm(x.text) for x in existing}
    subs: list[Assumption] = []
    for item in items:
        text = " ".join(str(item.get("text", "")).split())
        key = _norm(text)
        if (not key or key in seen or text.endswith("?")
                or len(text.split()) < config.ASSUMPTION_MIN_WORDS):
            continue
        seen.add(key)
        fields = {n: _opt(item.get(n)) for n in ("entity", "action", "object", "date", "location")}
        subs.append(Assumption(assumption_id=_next_assumption_id(parent.claim_id,
                                                                  existing + subs),
                               claim_id=parent.claim_id, text=text, **fields))
        if len(subs) >= max_n:
            break
    # a "split" into a single sub-assumption that restates the parent adds nothing
    return subs if len(subs) >= 2 else []


def suggest_followups(a: Assumption, reason: str, all_queries: list[Query],
                      all_assumptions: list[Assumption]) -> tuple[list[Query], list[Assumption]]:
    """New queries (always) and sub-assumptions (LLM only) for one unresolved assumption."""
    previous = [q for q in all_queries if q.assumption_id == a.assumption_id]
    listing = "\n".join(f"- {q.text}" for q in previous) or "- (none)"
    parsed = None
    if llm_client.is_configured():
        prompt = llm_client.load_prompt(
            FOLLOWUP_PROMPT, assumption=a.text, status=reason or "INSUFFICIENT_EVIDENCE",
            previous_queries=listing, max_queries=config.INVESTIGATION_MAX_FOLLOWUP_QUERIES,
            max_subassumptions=config.INVESTIGATION_MAX_SUBASSUMPTIONS)
        try:
            raw = llm_client.complete(prompt, max_tokens=config.INVESTIGATION_LLM_MAX_TOKENS)
            parsed = parse_followup(raw) if raw else None
        except Exception as exc:
            logger.warning("follow-up LLM call raised for %s: %s", a.assumption_id, exc)
    pairs, sub_items = parsed if parsed else ([], [])
    queries = build_followup_queries(pairs, a, previous, config.INVESTIGATION_MAX_FOLLOWUP_QUERIES)
    if not queries:  # model silent or all suggestions were repeats: use the templates
        queries = build_followup_queries(fallback_followup_queries(a), a, previous,
                                         config.INVESTIGATION_MAX_FOLLOWUP_QUERIES)
    subs = build_subassumptions(sub_items, a, all_assumptions,
                                config.INVESTIGATION_MAX_SUBASSUMPTIONS)
    return queries, subs


# --------------------------------------------------------------------------- #
# evaluation of the current state (unchanged module functions, Section 9 rules)
# --------------------------------------------------------------------------- #
def _leaves(assumptions: list[Assumption], tree: dict[str, AssumptionNode]) -> list[Assumption]:
    return [a for a in assumptions if not tree[a.assumption_id].children]


def _derive_parents(assumptions: list[Assumption], tree: dict[str, AssumptionNode],
                    verdicts: dict[str, AssumptionVerdict]) -> dict[str, AssumptionVerdict]:
    """Verdict of every split parent from its children (recursively, same AND rule)."""
    out = dict(verdicts)

    def resolve(aid: str) -> str:
        if aid in out:
            return out[aid].verdict
        node = tree[aid]
        kids = [resolve(k) for k in node.children]
        verdict = _combine(kids)
        out[aid] = AssumptionVerdict(
            assumption_id=aid, verdict=verdict, support_score=0.0, refute_score=0.0,
            evidence_strength=0.0, reason_code="SPLIT_INTO_SUBASSUMPTIONS",
            explanation="Split into " + ", ".join(node.children)
            + "; the verdict is derived from them (all parts must hold).")
        return verdict

    for a in assumptions:
        resolve(a.assumption_id)
    return out


def _evaluate(claims: list[Claim], assumptions: list[Assumption], docs: list[EvidenceDoc],
              tree: dict[str, AssumptionNode], cfg: AggregationConfig | None, dbg: dict[str, Any],
              tag: str) -> dict[str, Any]:
    """Run ranking -> NLI -> reliability -> independence -> aggregation on all current evidence."""
    leaves = _leaves(assumptions, tree)
    passages = _stage(f"{tag}.rank_evidence", lambda: rank_evidence(leaves, docs), [], dbg)
    nli = _stage(f"{tag}.verify_with_nli", lambda: verify_with_nli(leaves, passages), [], dbg)
    sources = _stage(f"{tag}.score_sources", lambda: score_sources(docs), [], dbg)
    clusters = _stage(f"{tag}.detect_independence", lambda: detect_independence(docs), [], dbg)
    leaf_verdicts = _stage(
        f"{tag}.aggregate_evidence",
        lambda: aggregate_evidence(leaves, passages, nli, sources, clusters, cfg), [], dbg)
    by_id = _derive_parents(assumptions, tree, {v.assumption_id: v for v in leaf_verdicts})
    # keep parents and leaves in assumption order (contract: one verdict per assumption)
    all_verdicts = [by_id[a.assumption_id] for a in assumptions if a.assumption_id in by_id]
    claim_verdicts, final = _stage(
        f"{tag}.aggregate_claims", lambda: aggregate_claims(claims, leaves, leaf_verdicts),
        ([], "UNVERIFIED"), dbg)
    return {"passages": passages, "nli": nli, "sources": sources, "clusters": clusters,
            "leaf_verdicts": leaf_verdicts, "verdicts": all_verdicts, "by_id": by_id,
            "claim_verdicts": claim_verdicts, "final": final, "leaves": leaves}


def _doc_summary(doc: EvidenceDoc, sources: dict[str, Any],
                 scores: dict[str, Any]) -> dict[str, Any]:
    info, score = sources.get(doc.doc_id), scores.get(doc.doc_id)
    return {"doc_id": doc.doc_id, "url": doc.url, "title": doc.title, "domain": doc.domain,
            "published_date": doc.published_date, "source_kind": doc.source_kind,
            "provider": (doc.metadata or {}).get("provider"),
            "country_hint": (doc.metadata or {}).get("sourcecountry")
            or (doc.metadata or {}).get("country"), "assumption_ids": doc.assumption_ids,
            "tier": info.tier if info else None, "score": score.score if score else None,
            "label": score.label if score else None, "rating": doc.fact_check_rating}


def inherit_assumption_links(docs: list[EvidenceDoc], tree: dict[str, AssumptionNode]) -> None:
    """A document found for a split parent also counts for each of its sub-assumptions.

    The investigation owns its document list (merge_docs returns copies), so updating the
    assumption_ids here does not touch any module's input.
    """
    def descendants(aid: str) -> list[str]:
        out: list[str] = []
        for kid in tree[aid].children:
            out.append(kid)
            out.extend(descendants(kid))
        return out

    parents = {aid: descendants(aid) for aid, node in tree.items() if node.children}
    for d in docs:
        extra = [c for p, kids in parents.items() if p in d.assumption_ids
                 for c in kids if c not in d.assumption_ids]
        if extra:
            d.assumption_ids = d.assumption_ids + list(dict.fromkeys(extra))


# --------------------------------------------------------------------------- #
# the loop
# --------------------------------------------------------------------------- #
def _drop_leaked(docs: list[EvidenceDoc], article: Any, dbg: dict[str, Any]) -> list[EvidenceDoc]:
    """v2.2: remove evidence that is the input article itself or comes from its own site."""
    kept, dropped = filter_leaked(docs, article.url if article else None)
    if dropped:
        dbg.setdefault("leakage_dropped", []).extend(dropped)
    return kept


def _providers_available() -> bool:
    return bool(config.TAVILY_API_KEY or config.GOOGLE_FACTCHECK_API_KEY
                or (config.NEWS_SOURCES_ENABLED and not config.FEVER_MODE))


def investigate(
    input_text: str,
    *,
    reference_date: date | None = None,
    cfg: AggregationConfig | None = None,
    max_rounds: int | None = None,
    on_event: EventSink | None = None,
) -> InvestigationResult:
    """Investigate an article (text or URL) round by round.

    Raises modules.article_fetcher.ArticleFetchError only when a URL cannot be fetched. Everything
    else degrades: a failing stage yields empty output (see pipeline._stage) and the loop ends.
    `on_event(dict)` receives a live feed ({"type": ...}) for the interface; its errors are ignored.
    """
    def emit(kind: str, **data: Any) -> None:
        if on_event is None:
            return
        try:
            on_event({"type": kind, **data})
        except Exception as exc:  # a broken listener must never stop the investigation
            logger.debug("event listener failed: %s", exc)

    rounds_limit = max(1, max_rounds or config.INVESTIGATION_MAX_ROUNDS)
    dbg: dict[str, Any] = {}
    emit("start", input=input_text[:300], max_rounds=rounds_limit)

    text, article = resolve_input(input_text)  # may raise ArticleFetchError (bad URL)
    if article:
        emit("article", article=to_dict(article))
        if reference_date is None and article.published_date:
            try:
                reference_date = date.fromisoformat(article.published_date)
            except ValueError:
                pass

    # ----- round 1: the normal pipeline stages -----
    emit("round_start", round=1, label="Extracting claims and first search")
    claims = _stage("r1.extract_claims", lambda: extract_claims(text, reference_date), [], dbg)
    emit("claims", claims=to_dict(claims))
    assumptions = _stage("r1.generate_assumptions", lambda: generate_assumptions(claims), [], dbg)
    emit("assumptions", assumptions=to_dict(assumptions), round=1)
    queries = _stage("r1.generate_queries", lambda: generate_queries(assumptions), [], dbg)
    emit("queries", queries=to_dict(queries), round=1)

    tree = {a.assumption_id: AssumptionNode(a.assumption_id, a.claim_id) for a in assumptions}
    docs = _stage("r1.retrieve_evidence", lambda: retrieve_evidence(queries), [], dbg)
    docs = _drop_leaked(docs, article, dbg)
    summaries: list[RoundSummary] = []
    resolved_at: dict[str, int] = {}
    stop_reason = ""
    state: dict[str, Any] = {}
    previous_ids: set[str] = set()

    new_docs_last = 0  # documents the previous follow-up added (0 in round 1: see below)
    queued_ids: list[str] = []  # query ids issued to produce the current round

    for rnd in range(1, rounds_limit + 1):
        state = _evaluate(claims, assumptions, docs, tree, cfg, dbg, f"r{rnd}")
        by_id = state["by_id"]
        score_list = score_sources_0_100(docs, state["sources"])
        sources = {s.doc_id: s for s in state["sources"]}
        scores = {s.doc_id: s for s in score_list}
        emit("evidence", round=rnd, docs=[_doc_summary(d, sources, scores) for d in docs])

        newly: list[str] = []
        for a in assumptions:
            v = by_id.get(a.assumption_id)
            if v and v.verdict != "UNVERIFIED" and a.assumption_id not in resolved_at:
                resolved_at[a.assumption_id] = rnd
                newly.append(a.assumption_id)
                tree[a.assumption_id].round_resolved = rnd
                emit("strike", round=rnd, assumption_id=a.assumption_id, verdict=v.verdict,
                     reason_code=v.reason_code, text=a.text)
        unresolved = [a.assumption_id for a in state["leaves"]
                      if by_id[a.assumption_id].verdict == "UNVERIFIED"]
        art = compute_article_score(state["claim_verdicts"])
        summary = RoundSummary(
            round=rnd, new_assumption_ids=[x for x in tree if x not in previous_ids and rnd > 1],
            new_query_ids=queued_ids if rnd > 1 else [q.query_id for q in queries],
            new_doc_count=new_docs_last if rnd > 1 else len(docs),
            newly_resolved=newly, unresolved=unresolved,
            verdicts={a.assumption_id: by_id[a.assumption_id].verdict for a in state["leaves"]},
            supported_percent=art.supported_percent)
        previous_ids = set(tree)
        summaries.append(summary)
        emit("verdicts", round=rnd, verdicts=to_dict(state["verdicts"]),
             claim_verdicts=to_dict(state["claim_verdicts"]), article_score=to_dict(art))

        # ----- decide whether to continue -----
        if not unresolved:
            stop_reason = "Every assumption has been settled."
            break
        if rnd == rounds_limit:
            stop_reason = f"Round limit reached ({rounds_limit})."
            break
        if rnd == 1 and not docs and not _providers_available():
            stop_reason = "No search source is configured, so there is nothing more to follow up."
            break
        if rnd > 1 and not newly and summary.new_doc_count == 0:
            stop_reason = "The last round found no new evidence and settled nothing."
            break

        # ----- follow up the unresolved assumptions -----
        emit("round_start", round=rnd + 1, label="Following up unresolved assumptions",
             unresolved=unresolved)
        new_queries: list[Query] = []
        new_assumptions: list[Assumption] = []
        for aid in unresolved:
            parent = next(a for a in assumptions if a.assumption_id == aid)
            reason = by_id[aid].reason_code
            qs, subs = suggest_followups(parent, reason, queries + new_queries,
                                         assumptions + new_assumptions)
            new_queries.extend(qs)
            if subs:
                new_assumptions.extend(subs)
                tree[aid].children = [s.assumption_id for s in subs]
                for s in subs:
                    tree[s.assumption_id] = AssumptionNode(
                        s.assumption_id, s.claim_id, parent_id=aid, round_added=rnd + 1)
            emit("followup", round=rnd + 1, parent=aid, reason=reason,
                 queries=to_dict(qs), sub_assumptions=to_dict(subs))
        if new_assumptions:
            assumptions = assumptions + new_assumptions
            sub_queries = _stage(f"r{rnd + 1}.generate_queries",
                                 lambda na=new_assumptions: generate_queries(na), [], dbg)
            new_queries.extend(sub_queries)
            emit("assumptions", assumptions=to_dict(new_assumptions), round=rnd + 1)
        if not new_queries:
            stop_reason = "No further leads could be generated."
            break
        queries = queries + new_queries
        emit("queries", queries=to_dict(new_queries), round=rnd + 1)
        found = _stage(f"r{rnd + 1}.retrieve_evidence",
                       lambda nq=new_queries: retrieve_evidence(nq), [], dbg)
        found = _drop_leaked(found, article, dbg)
        known = {d.doc_id for d in docs}
        docs = merge_docs(docs + found)
        new_docs_last = len({d.doc_id for d in docs} - known)
        queued_ids = [q.query_id for q in new_queries]
        inherit_assumption_links(docs, tree)

    # ----- assemble the final result (an ordinary FinalResult) -----
    claim_verdicts, final = state["claim_verdicts"], state["final"]
    explanation = _stage(
        "generate_explanation",
        lambda: generate_explanation({
            "final_verdict": final, "claims": claims, "assumptions": assumptions, "docs": docs,
            "passages": state["passages"], "nli_results": state["nli"],
            "sources": state["sources"], "clusters": state["clusters"],
            "assumption_verdicts": state["verdicts"], "claim_verdicts": claim_verdicts}),
        "No explanation available.", dbg)
    dbg["evidence_digest"] = _stage(  # v2.2: extractive digest (quotes, not LLM text)
        "evidence_digest", lambda: build_digest(
            assumptions, state["passages"], docs, state["sources"], state["clusters"],
            state["nli"]), {}, dbg)
    dbg["confidence"] = assumption_confidence(state["verdicts"])  # v2.2: HIGH / MEDIUM / LOW / N/A
    result_final = FinalResult(
        input_text=text, final_verdict=final, claims=claims, assumptions=assumptions,
        queries=queries, docs=docs, passages=state["passages"], nli_results=state["nli"],
        sources=state["sources"], clusters=state["clusters"],
        assumption_verdicts=state["verdicts"], claim_verdicts=claim_verdicts,
        explanation=explanation, debug=dbg)
    result = InvestigationResult(
        input_text=input_text, final=result_final,
        article_score=compute_article_score(claim_verdicts),
        source_scores=score_sources_0_100(docs, state["sources"]),
        rounds=summaries, tree=list(tree.values()), article=article, stop_reason=stop_reason,
        debug=dbg)
    emit("done", result=to_dict(result), report=format_report(result))
    logger.info("investigate -> %s, article %s (%.0f%% supported) after %d round(s): %s",
                final, result.article_score.status, result.article_score.supported_percent,
                len(summaries), stop_reason)
    return result


# --------------------------------------------------------------------------- #
# plain-text report
# --------------------------------------------------------------------------- #
def format_report(r: InvestigationResult) -> str:
    """Readable text report built only from real fields (never free-form LLM text)."""
    s = r.article_score
    lines = ["CLAIMLENS INVESTIGATION REPORT", "=" * 30]
    if r.article:
        lines += [f"Article: {r.article.title}", f"URL: {r.article.url}"]
    lines += [
        f"Article result: {s.status}  ({s.supported}/{s.total_claims} claims supported = "
        f"{s.supported_percent:g}%, needs {s.threshold_percent:g}%)",
        f"Why: {s.reason}",
        f"Claims: {s.supported} supported, {s.refuted} refuted, {s.unverified} unverified",
        f"Rounds: {len(r.rounds)}  (stopped: {r.stop_reason})", ""]
    for rd in r.rounds:
        lines.append(f"Round {rd.round}: {rd.new_doc_count} new document(s); settled "
                     f"{', '.join(rd.newly_resolved) or 'nothing'}; "
                     f"{rd.supported_percent:g}% of claims supported")
    lines += ["", r.final.explanation]
    return "\n".join(lines)


def _plain_cli_events(event: dict[str, Any]) -> None:  # pragma: no cover - demo helper
    if event["type"] in ("round_start", "strike", "followup"):
        logger.info("%s", {k: v for k, v in event.items() if k in ("type", "round", "assumption_id",
                                                                    "verdict", "parent")})


if __name__ == "__main__":  # pragma: no cover
    import sys

    config.setup_logging()
    default = "Company X launched a new AI model in Hyderabad in March 2026."
    target = " ".join(sys.argv[1:]) or default
    print(format_report(investigate(target, on_event=_plain_cli_events)))  # noqa: T201
