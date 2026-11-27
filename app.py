"""Streamlit UI (Phase 14, Section 8.8).

STATUS: Prototype (run headless with Streamlit's AppTest on offline doubles; not yet used with
live APIs or reviewed visually in a browser).

Uses ONLY verify_claim() and FinalResult from the backend. It never hides intermediate results
behind a single prediction: claims, assumptions, queries, retrieved evidence, relevance, NLI
labels, reliability tiers, independence clusters, assumption verdicts and the explanation are all
shown. Streamlit-only concerns live here, never in modules/.

Run: streamlit run app.py
"""
from __future__ import annotations

import dataclasses
import json
from datetime import date
from typing import Any

import streamlit as st

import config
from modules import llm_client
from pipeline import verify_claim
from schemas import AggregationConfig, FinalResult

VERDICT_COLOUR = {"SUPPORTED": "green", "REFUTED": "red", "UNVERIFIED": "orange"}
VERDICT_MEANING = {
    "SUPPORTED": "Independent, reliable evidence backs every checked assumption.",
    "REFUTED": "Reliable evidence contradicts at least one assumption.",
    "UNVERIFIED": "Evidence is missing, too weak, or in unresolved conflict. "
                  "This is not a claim that the statement is false.",
}
EXAMPLES = {
    "(type your own)": "",
    "Landmark": "The Eiffel Tower is located in Paris, France.",
    "Space": "India's Chandrayaan-3 landed near the lunar south pole in August 2023.",
    "Science": "Water boils at 100 degrees Celsius at sea level.",
    "Mixed": "The Great Wall of China is visible from the Moon with the naked eye.",
}


# --------------------------------------------------------------------------- #
# Pure helpers (no Streamlit calls): turn a FinalResult into display rows
# --------------------------------------------------------------------------- #
def tier_names() -> dict[str, str]:
    """Tier id -> display name from data/source_tiers.json ({} if unreadable)."""
    try:
        with open(config.SOURCE_TIERS_PATH, encoding="utf-8") as fh:
            return {str(k): str(v) for k, v in json.load(fh).get("tier_names", {}).items()}
    except (OSError, ValueError):
        return {}


def evidence_rows(r: FinalResult) -> list[dict[str, Any]]:
    """One row per retrieved document with its tier and independence cluster."""
    source = {s.doc_id: s for s in r.sources}
    cluster = {d: c for c in r.clusters for d in c.doc_ids}
    names = tier_names()
    rows = []
    for d in r.docs:
        s, c = source.get(d.doc_id), cluster.get(d.doc_id)
        rows.append({
            "title": d.title or d.domain, "domain": d.domain, "kind": d.source_kind,
            "tier": f"{s.tier} - {names.get(str(s.tier), '')}" if s else "",
            "weight": s.weight if s else None,
            "cluster": c.cluster_id if c else "", "cluster_size": len(c.doc_ids) if c else 0,
            "representative": bool(c and c.representative_doc_id == d.doc_id),
            "fact_check_rating": d.fact_check_rating or "", "published": d.published_date or "",
            "url": d.url})
    return rows


def passage_rows(r: FinalResult) -> list[dict[str, Any]]:
    """One row per ranked passage joined with its NLI result and source (by IDs only)."""
    nli = {n.passage_id: n for n in r.nli_results}
    doc = {d.doc_id: d for d in r.docs}
    source = {s.doc_id: s for s in r.sources}
    rows = []
    for p in r.passages:
        n, d, s = nli.get(p.passage_id), doc.get(p.doc_id), source.get(p.doc_id)
        rows.append({
            "assumption": p.assumption_id, "passage": p.text, "relevance": round(p.relevance, 3),
            "NLI": n.label if n else "(none)",
            "p_entail": round(n.p_entailment, 3) if n else None,
            "p_contradict": round(n.p_contradiction, 3) if n else None,
            "p_neutral": round(n.p_neutral, 3) if n else None,
            "tier": s.tier if s else None, "domain": d.domain if d else "",
            "url": d.url if d else ""})
    return rows


def cluster_rows(r: FinalResult) -> list[dict[str, Any]]:
    doc = {d.doc_id: d for d in r.docs}
    return [{"cluster": c.cluster_id, "documents": len(c.doc_ids), "reason": c.reason,
             "representative": doc[c.representative_doc_id].domain
             if c.representative_doc_id in doc else c.representative_doc_id,
             "domains": ", ".join(sorted({doc[x].domain for x in c.doc_ids if x in doc}))}
            for c in r.clusters]


def summary_counts(r: FinalResult) -> dict[str, int]:
    return {"Claims": len(r.claims), "Assumptions": len(r.assumptions), "Queries": len(r.queries),
            "Documents": len(r.docs), "Independent origins": len(r.clusters),
            "Passages": len(r.passages)}


def configuration_warnings() -> list[str]:
    """Plain-language reasons why the pipeline will return little or nothing."""
    warnings = []
    if not llm_client.is_configured():
        warnings.append("No LLM configured (LLM_MODEL plus HF_TOKEN, or LLM_BASE_URL + "
                        "LLM_API_KEY): claims are split by sentence and assumptions fall back "
                        "to the claim text.")
    if not config.TAVILY_API_KEY:
        warnings.append("TAVILY_API_KEY is not set: web retrieval is off, so the result will "
                        "be UNVERIFIED for lack of evidence.")
    if not config.GOOGLE_FACTCHECK_API_KEY:
        warnings.append("GOOGLE_FACTCHECK_API_KEY is not set: fact-check records are skipped.")
    return warnings


def result_as_json(r: FinalResult) -> str:
    return json.dumps(dataclasses.asdict(r), indent=2, default=str)


def df(rows: list[dict[str, Any]]) -> Any:
    """st.dataframe wants a column-keyed mapping; keeps row order and handles empty lists."""
    return {k: [row[k] for row in rows] for k in rows[0]} if rows else {}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def render_verdict_tab(r: FinalResult) -> None:
    texts = {a.assumption_id: a for a in r.assumptions}
    doc = {d.doc_id: d for d in r.docs}
    passage = {p.passage_id: p for p in r.passages}
    source = {s.doc_id: s for s in r.sources}
    cluster = {c.cluster_id: c for c in r.clusters}
    names = tier_names()

    for n, v in enumerate(r.assumption_verdicts, start=1):
        a = texts.get(v.assumption_id)
        colour = VERDICT_COLOUR[v.verdict]
        with st.container(border=True):
            st.markdown(f"**Assumption {n}** ({v.assumption_id}): {a.text if a else '?'}")
            st.markdown(f":{colour}[**{v.verdict}**] `{v.reason_code}`")
            if v.explanation:
                st.caption(v.explanation)
            c1, c2, c3 = st.columns(3)
            c1.metric("Support score", f"{v.support_score:.2f}")
            c2.metric("Refute score", f"{v.refute_score:.2f}")
            c3.metric("Evidence balance", f"{v.evidence_strength:.2f}",
                      help="Balance of evidence only. It is NOT a calibrated probability.")
            if not v.used_evidence:
                st.info("No evidence passage was retrieved and judged relevant.")
            for e in v.used_evidence:
                d, p, s, c = (doc.get(e.doc_id), passage.get(e.passage_id), source.get(e.doc_id),
                              cluster.get(e.cluster_id))
                title = d.title if d and d.title else e.doc_id
                head = f"[{title}]({d.url})" if d else title
                side = "supports" if e.contribution > 0 else "contradicts"
                st.markdown(f"- {head} **{side}** (NLI {e.label}, contribution "
                            f"{e.contribution:+.2f})")
                if p:
                    st.markdown(f"  > {p.text}")
                bits = []
                if s:
                    bits.append(f"Tier {s.tier} ({names.get(str(s.tier), '')})")
                bits.append(f"1 of {len(c.doc_ids)} documents in one origin" if c and
                            len(c.doc_ids) > 1 else "independent origin")
                if d and d.fact_check_rating:
                    bits.append(f"fact-check rating: {d.fact_check_rating}")
                st.caption(" | ".join(bits))


def render_result(r: FinalResult) -> None:
    colour = VERDICT_COLOUR[r.final_verdict]
    st.markdown(f"## Final verdict: :{colour}[{r.final_verdict}]")
    st.caption(VERDICT_MEANING[r.final_verdict])
    cols = st.columns(len(summary_counts(r)))
    for col, (label, value) in zip(cols, summary_counts(r).items(), strict=True):
        col.metric(label, value)
    if r.debug.get("errors"):
        st.error("Some stages failed and were skipped: " + ", ".join(r.debug["errors"]))

    tabs = st.tabs(["Verdict & evidence", "Claims & assumptions", "Queries", "Documents",
                    "Passages & NLI", "Independence", "Debug"])
    with tabs[0]:
        for cv in r.claim_verdicts:
            claim = next((c for c in r.claims if c.claim_id == cv.claim_id), None)
            st.markdown(f"**Claim {cv.claim_id}** :{VERDICT_COLOUR[cv.verdict]}[{cv.verdict}]: "
                        f"{claim.text if claim else ''}")
        render_verdict_tab(r)
        with st.expander("Plain-text explanation"):
            st.text(r.explanation)
        st.download_button("Download explanation (.txt)", r.explanation,
                           "claimlens_explanation.txt")
        st.download_button("Download full result (.json)", result_as_json(r),
                           "claimlens_result.json", mime="application/json")
    with tabs[1]:
        st.dataframe(df([dataclasses.asdict(c) for c in r.claims]))
        st.dataframe(df([dataclasses.asdict(a) for a in r.assumptions]),
)
    with tabs[2]:
        st.dataframe(df([dataclasses.asdict(q) for q in r.queries]))
    with tabs[3]:
        st.dataframe(df(evidence_rows(r)), column_config={
            "url": st.column_config.LinkColumn("url")})
        for d in r.docs:
            with st.expander(f"{d.title or d.domain} ({d.domain})"):
                st.write(d.text)
    with tabs[4]:
        st.dataframe(df(passage_rows(r)))
    with tabs[5]:
        st.caption("Copies and same-publisher pages share one origin and are counted once.")
        st.dataframe(df(cluster_rows(r)))
    with tabs[6]:
        st.json(r.debug)


def main() -> None:
    config.setup_logging()
    st.set_page_config(page_title="ClaimLens", page_icon="🔎", layout="wide")
    st.title("🔎 ClaimLens")
    st.caption("Explainable multi-source claim verification: claim → evidence → NLI → source "
               "reliability and independence → conflict-aware verdict. Not a fake-news classifier.")

    with st.sidebar:
        st.header("Options")
        ref = st.date_input("Reference date (for 'yesterday', 'today')", value=date.today())
        st.subheader("Ablations")
        st.caption("Switch components off to see how the verdict changes.")
        use_rel = st.checkbox("Source reliability weighting", value=True)
        use_ind = st.checkbox("Independence (collapse copies)", value=True)
        conflict = st.checkbox("Conflict-aware aggregation", value=True)
        for w in configuration_warnings():
            st.warning(w)

    example = st.selectbox("Example inputs", list(EXAMPLES))
    text = st.text_area("Paste a claim, post or article", value=EXAMPLES[example], height=160,
                        key=f"input-{example}")
    if st.button("Verify", type="primary") and text.strip():
        cfg = AggregationConfig(use_reliability=use_rel, use_independence=use_ind,
                                conflict_aware=conflict)
        with st.spinner("Running the pipeline (retrieval and NLI can take a while)..."):
            st.session_state["result"] = verify_claim(text, reference_date=ref, cfg=cfg)
    elif st.session_state.get("result") is None:
        st.info("Enter a claim and press **Verify**.")

    result = st.session_state.get("result")
    if result is not None:
        render_result(result)


main()
