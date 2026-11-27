"""Evaluation harness (Phase 13, Master Prompt Section 10).

STATUS: Prototype (unit-tested offline with the doubles in tests/fakes.py; the FEVER subset, the
self-curated set and the live APIs have not been run in the build sandbox).

Loads the FEVER subset and the self-curated set, runs the baselines B1-B4, the proposed system and
three ablations, computes metrics at all four levels and writes results/<timestamp>/.
No verification logic lives here: every system is the real modules called with a different
AggregationConfig (or, for B2 / B1, a deliberately simpler input). Retrieval is run ONCE per claim,
so every system sees exactly the same evidence.

Systems
  B1        TF-IDF + logistic regression fake-news classifier (REAL -> SUPPORTED, FAKE -> REFUTED);
            scored only on gold claims that are not UNVERIFIED; NOT a like-for-like task.
  B2        NLI on retrieved evidence (first window of each doc, no ranking), no reliability,
            no independence, majority vote of NLI labels.
  B3        B2 + SBERT semantic ranking.
  B4        B3 + source reliability weighting (weighted S/R decision rule, no cluster collapsing).
  proposed  B4 + independence collapsing + conflict-aware aggregation + explanation.
  ablations proposed minus one component: no_reliability, no_independence, no_conflict_aware,
            no_decomposition (v2.1: the claim itself is the only assumption).

Metrics (Section 10.2): claim-level, assumption-level (on GOLD assumptions, plus NLI-only accuracy
on gold evidence), retrieval Precision@k / Recall@k, and pairwise source-independence P / R / F1.

Run:  python evaluate.py --dataset fever --split dev --limit 50
      python evaluate.py --dataset self_curated --split dev
      python evaluate.py --validate-data            (checks data/self_curated/claims.jsonl)
The test split is only run with --allow-test; do that once, at the very end.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import config
import pipeline
from modules.aggregator import aggregate_claims, aggregate_evidence
from modules.assumptions import generate_queries
from modules.nli_verifier import verify_with_nli
from modules.ranker import rank_evidence, split_into_windows
from modules.reliability import detect_independence, score_sources
from modules.retriever import retrieve_evidence
from schemas import AggregationConfig, Assumption, FinalResult, Passage, canonical_url

logger = logging.getLogger(__name__)

LABELS = ("SUPPORTED", "REFUTED", "UNVERIFIED")
CASE_TYPES = ("normal", "conflicting", "too_new", "copied_wire")
SECRET_KEYS = {"TAVILY_API_KEY", "GOOGLE_FACTCHECK_API_KEY", "HF_TOKEN"}

# Aggregation configurations for every system built from the real modules.
SYSTEM_CONFIGS: dict[str, AggregationConfig] = {
    "B3": AggregationConfig(use_reliability=False, use_independence=False, conflict_aware=False),
    "B4": AggregationConfig(use_reliability=True, use_independence=False, conflict_aware=True),
    "proposed": AggregationConfig(),
    "no_reliability": AggregationConfig(use_reliability=False),
    "no_independence": AggregationConfig(use_independence=False),
    "no_conflict_aware": AggregationConfig(conflict_aware=False),
}
B2_CONFIG = SYSTEM_CONFIGS["B3"]  # same aggregation as B3; only the passages differ (unranked)
SYSTEM_ORDER = ["B1", "B2", "B3", "B4", "proposed", "no_reliability", "no_independence",
                "no_conflict_aware", "no_decomposition"]


# --------------------------------------------------------------------------- #
# Records and datasets
# --------------------------------------------------------------------------- #
@dataclass
class EvalRecord:
    """One evaluation item, independent of the dataset it came from."""

    id: str
    text: str
    gold_verdict: str
    dataset: str
    gold_assumptions: list[tuple[str, str]] = field(default_factory=list)  # (text, verdict)
    gold_evidence_urls: list[str] = field(default_factory=list)
    gold_independence_groups: list[list[str]] = field(default_factory=list)
    case_type: str = ""
    gold_tiers: dict[str, int] = field(default_factory=dict)  # v2.2: url -> annotated tier 1..4


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
    return rows


def load_fever(path: Path | None = None) -> list[EvalRecord]:
    """Load the subset written by scripts/make_fever_subset.py."""
    path = path or config.FEVER_SUBSET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Create it with: python scripts/make_fever_subset.py --input "
            "<shared_task_dev.jsonl>")
    records = []
    for d in _read_jsonl(path):
        if d.get("label") not in LABELS:
            raise ValueError(f"{path}: record {d.get('id')} has invalid label {d.get('label')!r}")
        urls = [f"https://en.wikipedia.org/wiki/{p}" for p in d.get("gold_pages", [])]
        records.append(EvalRecord(id=str(d["id"]), text=d["claim"], gold_verdict=d["label"],
                                  dataset="fever", gold_evidence_urls=urls))
    return records


def validate_self_curated_record(d: dict[str, Any]) -> list[str]:
    """Return the list of problems in one self-curated record (empty list = valid)."""
    problems: list[str] = []
    for key in ("id", "claim", "gold_verdict", "assumptions", "gold_evidence_urls", "annotator",
                "cross_checker", "cross_checker_verdict", "date_checked"):
        if key not in d:
            problems.append(f"missing field '{key}'")
    if problems:
        return problems
    if d["gold_verdict"] not in LABELS:
        problems.append(f"gold_verdict {d['gold_verdict']!r} not in {LABELS}")
    if d["cross_checker_verdict"] not in LABELS:
        problems.append(f"cross_checker_verdict {d['cross_checker_verdict']!r} not in {LABELS}")
    if d["annotator"] == d["cross_checker"]:
        problems.append("annotator and cross_checker must be different people")
    if not isinstance(d["assumptions"], list) or not d["assumptions"]:
        problems.append("assumptions must be a non-empty list")
    else:
        for i, a in enumerate(d["assumptions"]):
            if not isinstance(a, dict) or not a.get("text") or a.get("gold_verdict") not in LABELS:
                problems.append(f"assumptions[{i}] needs 'text' and a valid 'gold_verdict'")
    tiers = d.get("source_reliability") or {}
    if not isinstance(tiers, dict) or any(
            not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 4
            for v in tiers.values()):
        problems.append("source_reliability must map each URL to a tier from 1 to 4")
    if d.get("case_type") and d["case_type"] not in CASE_TYPES:
        problems.append(f"case_type {d['case_type']!r} not in {CASE_TYPES}")
    if d["gold_verdict"] != "UNVERIFIED" and not d["gold_evidence_urls"]:
        problems.append("a SUPPORTED/REFUTED claim needs gold_evidence_urls")
    return problems


def load_self_curated(path: Path | None = None) -> list[EvalRecord]:
    """Load and validate the team-annotated set; annotator disagreements are logged."""
    path = path or config.SELF_CURATED_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See data/self_curated/README.md for the format.")
    records, disagreements = [], 0
    for d in _read_jsonl(path):
        problems = validate_self_curated_record(d)
        if problems:
            raise ValueError(f"{path}: record {d.get('id', '?')}: {'; '.join(problems)}")
        if d["cross_checker_verdict"] != d["gold_verdict"]:
            disagreements += 1
            logger.warning("annotator disagreement on %s: %s says %s, %s says %s", d["id"],
                           d["annotator"], d["gold_verdict"], d["cross_checker"],
                           d["cross_checker_verdict"])
        records.append(EvalRecord(
            id=str(d["id"]), text=d["claim"], gold_verdict=d["gold_verdict"],
            dataset="self_curated",
            gold_assumptions=[(a["text"], a["gold_verdict"]) for a in d["assumptions"]],
            gold_evidence_urls=list(d["gold_evidence_urls"]),
            gold_independence_groups=[list(g) for g in d.get("gold_independence_groups", [])],
            gold_tiers={str(u): int(t) for u, t in (d.get("source_reliability") or {}).items()},
            case_type=d.get("case_type") or ("conflicting" if d.get("conflicting_evidence")
                                             else "normal")))
    logger.info("loaded %d self-curated claims (%d annotator disagreements)", len(records),
                disagreements)
    return records


def split_records(records: list[EvalRecord], dev_fraction: float = config.EVAL_DEV_FRACTION,
                  seed: int = config.RANDOM_SEED) -> tuple[list[EvalRecord], list[EvalRecord]]:
    """Deterministic, label-stratified dev/test split (hash of seed + id decides the order)."""
    dev: list[EvalRecord] = []
    test: list[EvalRecord] = []
    for label in LABELS:
        group = sorted((r for r in records if r.gold_verdict == label),
                       key=lambda r: hashlib.sha1(f"{seed}:{r.id}".encode()).hexdigest())
        cut = round(len(group) * dev_fraction)
        dev.extend(group[:cut])
        test.extend(group[cut:])
    order = {r.id: i for i, r in enumerate(records)}  # keep the original file order
    return sorted(dev, key=lambda r: order[r.id]), sorted(test, key=lambda r: order[r.id])


# --------------------------------------------------------------------------- #
# Metrics (pure functions)
# --------------------------------------------------------------------------- #
def classification_report(y_true: list[str], y_pred: list[str],
                          labels: tuple[str, ...] = LABELS) -> dict[str, Any]:
    """Accuracy, per-class precision / recall / F1, macro-F1 and the confusion matrix."""
    from sklearn.metrics import precision_recall_fscore_support

    n = len(y_true)
    if n == 0:
        return {"n": 0, "accuracy": None, "macro_f1": None, "per_class": {}, "confusion": {}}
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    confusion = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred, strict=True):
        if t in confusion and p in confusion[t]:
            confusion[t][p] += 1
    return {
        "n": n,
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred, strict=True)) / n,
        "macro_f1": float(f1.mean()),
        "per_class": {lab: {"precision": float(precision[i]), "recall": float(recall[i]),
                            "f1": float(f1[i]), "support": int(support[i])}
                      for i, lab in enumerate(labels)},
        "confusion": confusion,
    }


def tier_accuracy(docs: list, sources: list, gold_tiers: dict[str, int]) -> dict[str, int]:
    """v2.2: compare our source tier with the annotated tier for each gold URL we retrieved.

    Returns counts: n (gold URLs retrieved and tiered), exact, within_one, not_retrieved.
    """
    predicted = {s.doc_id: s.tier for s in sources}
    by_url = {norm_url(d.url): predicted.get(d.doc_id) for d in docs}
    out = {"n": 0, "exact": 0, "within_one": 0, "not_retrieved": 0}
    for url, gold in gold_tiers.items():
        pred = by_url.get(norm_url(url))
        if pred is None:
            out["not_retrieved"] += 1
            continue
        out["n"] += 1
        out["exact"] += int(pred == gold)
        out["within_one"] += int(abs(pred - gold) <= 1)
    return out


def norm_url(url: str) -> str:
    """Comparable form of a URL: canonical, no www / mobile prefix, decoded path, lower-case."""
    parts = urlsplit(canonical_url(url))
    host = parts.netloc.removeprefix("www.").replace(".m.wikipedia.org", ".wikipedia.org")
    path = unquote(parts.path).replace(" ", "_")
    return f"{host}{path}".lower()


def precision_recall_at_k(ranked_urls: list[str], gold_urls: list[str],
                          k: int) -> tuple[float, float]:
    """Precision@k over the returned top-k and Recall@k against gold (0.0 when undefined)."""
    gold = {norm_url(u) for u in gold_urls}
    top: list[str] = []
    for u in ranked_urls:
        key = norm_url(u)
        if key not in top:
            top.append(key)
        if len(top) == k:
            break
    hits = len([u for u in top if u in gold])
    return (hits / len(top) if top else 0.0), (hits / len(gold) if gold else 0.0)


def independence_pair_counts(docs: list, clusters: list,
                             gold_groups: list[list[str]]) -> dict[str, int]:
    """Pairwise 'same origin' decisions on documents that appear in the gold groups."""
    gold_group_of = {norm_url(u): i for i, g in enumerate(gold_groups) for u in g}
    cluster_of = {d: c.cluster_id for c in clusters for d in c.doc_ids}
    known = [d for d in docs if norm_url(d.url) in gold_group_of]
    tp = fp = fn = tn = 0
    for i in range(len(known)):
        for j in range(i + 1, len(known)):
            a, b = known[i], known[j]
            gold_same = gold_group_of[norm_url(a.url)] == gold_group_of[norm_url(b.url)]
            ca, cb = cluster_of.get(a.doc_id), cluster_of.get(b.doc_id)
            pred_same = ca is not None and ca == cb
            tp += gold_same and pred_same
            fp += (not gold_same) and pred_same
            fn += gold_same and (not pred_same)
            tn += (not gold_same) and (not pred_same)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def prf_from_counts(c: dict[str, int]) -> dict[str, float | None]:
    p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else None
    r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": p, "recall": r, "f1": f}


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# --------------------------------------------------------------------------- #
# Baseline B1: TF-IDF + logistic regression
# --------------------------------------------------------------------------- #
_LIAR_REAL = {"true", "mostly-true", "half-true"}
_LIAR_FAKE = {"barely-true", "false", "pants-fire"}


def load_b1_training_data(path: Path) -> tuple[list[str], list[str]]:
    """Read a LIAR train.tsv (label col 2, statement col 3) or a CSV with columns text,label.

    LIAR is binarised as: true / mostly-true / half-true -> REAL; barely-true / false /
    pants-fire -> FAKE. CSV labels may be REAL/FAKE or 1/0.
    """
    texts: list[str] = []
    labels: list[str] = []
    with open(path, encoding="utf-8", newline="") as fh:
        if path.suffix.lower() == ".tsv":
            for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(row) < 3:
                    continue
                label = row[1].strip().lower()
                if label in _LIAR_REAL | _LIAR_FAKE:
                    texts.append(row[2])
                    labels.append("REAL" if label in _LIAR_REAL else "FAKE")
        else:
            for row in csv.DictReader(fh):
                label = str(row.get("label", "")).strip().upper()
                label = {"1": "REAL", "0": "FAKE", "TRUE": "REAL", "FALSE": "FAKE"}.get(label,
                                                                                         label)
                if row.get("text") and label in ("REAL", "FAKE"):
                    texts.append(row["text"])
                    labels.append(label)
    if len(set(labels)) < 2:
        raise ValueError(f"{path}: need both REAL and FAKE examples to train B1")
    return texts, labels


def train_b1(path: Path | None = None) -> Any:
    """Fit the B1 text-only classifier (fixed seed). Raises FileNotFoundError if no data."""
    path = path or config.B1_TRAIN_PATH
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    if not path.exists():
        raise FileNotFoundError(f"B1 training data not found at {path} (Decision D5: LIAR)")
    texts, labels = load_b1_training_data(path)
    model = make_pipeline(
        TfidfVectorizer(max_features=config.B1_MAX_FEATURES, ngram_range=(1, 2),
                        stop_words="english"),
        LogisticRegression(max_iter=1000, random_state=config.RANDOM_SEED))
    model.fit(texts, labels)
    logger.info("B1 trained on %d statements", len(texts))
    return model


def b1_predict(model: Any, text: str) -> str:
    """REAL -> SUPPORTED, FAKE -> REFUTED."""
    return "SUPPORTED" if model.predict([text])[0] == "REAL" else "REFUTED"


# --------------------------------------------------------------------------- #
# Running the systems on one record
# --------------------------------------------------------------------------- #
@dataclass
class RecordRun:
    """Everything produced for one record (proposed-system stages are shared by all systems)."""

    record: EvalRecord
    base: FinalResult
    predictions: dict[str, str] = field(default_factory=dict)
    latency: dict[str, float] = field(default_factory=dict)  # seconds per claim, per system
    ranked_urls: list[str] = field(default_factory=list)
    gold_assumption: dict[str, Any] | None = None  # filled by run_gold_assumptions


def _final_verdict(base: FinalResult, aggregation: AggregationConfig,
                   passages: list[Passage] | None = None, nli: list | None = None) -> str:
    verdicts = aggregate_evidence(
        base.assumptions, base.passages if passages is None else passages,
        base.nli_results if nli is None else nli, base.sources, base.clusters, aggregation)
    return aggregate_claims(base.claims, base.assumptions, verdicts)[1]


def unranked_passages(assumptions: list[Assumption], docs: list) -> list[Passage]:
    """B2 input: the first windows of each retrieved document, relevance fixed at 1.0."""
    out: list[Passage] = []
    counts: dict[str, int] = {}
    for a in assumptions:
        for d in docs:
            if a.assumption_id not in d.assumption_ids:
                continue
            for w in split_into_windows(d.text)[: config.B2_WINDOWS_PER_DOC]:
                n = counts.get(d.doc_id, 0)
                counts[d.doc_id] = n + 1
                out.append(Passage(f"{d.doc_id}#{n}", d.doc_id, a.assumption_id, w, 1.0))
    return out


def ranked_doc_urls(base: FinalResult) -> list[str]:
    """Retrieved documents ordered by their best passage relevance (then retrieval order)."""
    best: dict[str, float] = {}
    for p in base.passages:
        best[p.doc_id] = max(best.get(p.doc_id, 0.0), p.relevance)
    order = {d.doc_id: i for i, d in enumerate(base.docs)}
    ordered = sorted(base.docs, key=lambda d: (-best.get(d.doc_id, -1.0), order[d.doc_id]))
    return [d.url for d in ordered]


def _timing(base: FinalResult, *skip: str) -> float:
    """Seconds the shared pipeline spent, minus the stages named in `skip`."""
    timings = base.debug.get("timings_s", {}) if isinstance(base.debug, dict) else {}
    return float(sum(v for k, v in timings.items() if k not in skip))


def no_decomposition_run(base: FinalResult) -> tuple[str, float]:
    """Ablation: skip assumption generation; every claim is checked as ONE assumption.

    Reuses the claims already extracted for `base`, then runs the real modules from query
    generation onward. Returns (final verdict, seconds including claim extraction).
    """
    started = time.perf_counter()
    assumptions = [Assumption(f"{c.claim_id}.a1", c.claim_id, " ".join(c.text.split()))
                   for c in base.claims]
    queries = generate_queries(assumptions)
    docs = retrieve_evidence(queries)
    passages = rank_evidence(assumptions, docs)
    nli = verify_with_nli(assumptions, passages)
    verdicts = aggregate_evidence(assumptions, passages, nli, score_sources(docs),
                                  detect_independence(docs), SYSTEM_CONFIGS["proposed"])
    final = aggregate_claims(base.claims, assumptions, verdicts)[1]
    extraction = float(base.debug.get("timings_s", {}).get("extract_claims", 0.0))
    return final, extraction + time.perf_counter() - started


def run_systems(record: EvalRecord, b1_model: Any | None = None) -> RecordRun:
    """Run retrieval + models once, then every system on the same evidence."""
    base = pipeline.verify_claim(record.text, cfg=SYSTEM_CONFIGS["proposed"])
    run = RecordRun(record=record, base=base, ranked_urls=ranked_doc_urls(base))
    preds, lat = run.predictions, run.latency
    shared = _timing(base)  # the same evidence serves every aggregation-only variant
    preds["proposed"] = base.final_verdict
    lat["proposed"] = shared
    for name in ("B3", "B4", "no_reliability", "no_independence", "no_conflict_aware"):
        t0 = time.perf_counter()
        preds[name] = _final_verdict(base, SYSTEM_CONFIGS[name])
        lat[name] = shared + time.perf_counter() - t0
    try:  # B2: NLI on unranked passages (no SBERT ranking, so its stage time is dropped)
        t0 = time.perf_counter()
        b2_passages = unranked_passages(base.assumptions, base.docs)
        b2_nli = verify_with_nli(base.assumptions, b2_passages)
        preds["B2"] = _final_verdict(base, B2_CONFIG, b2_passages, b2_nli)
        lat["B2"] = _timing(base, "rank_evidence", "verify_with_nli") + time.perf_counter() - t0
    except Exception:  # noqa: BLE001 - one broken baseline must not stop the evaluation
        logger.exception("B2 failed on %s", record.id)
        preds["B2"] = "UNVERIFIED"
    try:  # v2.1 ablation: no assumption decomposition
        preds["no_decomposition"], lat["no_decomposition"] = no_decomposition_run(base)
    except Exception:  # noqa: BLE001
        logger.exception("no_decomposition failed on %s", record.id)
        preds["no_decomposition"] = "UNVERIFIED"
    if b1_model is not None:
        t0 = time.perf_counter()
        preds["B1"] = b1_predict(b1_model, record.text)
        lat["B1"] = time.perf_counter() - t0
    return run


def run_gold_assumptions(run: RecordRun) -> None:
    """Assumption-level evaluation: verify the GOLD assumptions with the proposed system."""
    rec = run.record
    if not rec.gold_assumptions:
        return
    assumptions = [Assumption(f"c1.a{i}", "c1", text)
                   for i, (text, _v) in enumerate(rec.gold_assumptions, start=1)]
    try:
        queries = generate_queries(assumptions)
        docs = retrieve_evidence(queries)
        passages = rank_evidence(assumptions, docs)
        nli = verify_with_nli(assumptions, passages)
        verdicts = aggregate_evidence(assumptions, passages, nli, score_sources(docs),
                                      detect_independence(docs), SYSTEM_CONFIGS["proposed"])
    except Exception:  # noqa: BLE001
        logger.exception("gold-assumption run failed on %s", rec.id)
        return
    gold_urls = {norm_url(u) for u in rec.gold_evidence_urls}
    url_of = {d.doc_id: norm_url(d.url) for d in docs}
    doc_of_passage = {p.passage_id: p.doc_id for p in passages}
    nli_only: list[str] = []
    for a in assumptions:  # NLI-only label from passages that come from gold evidence documents
        labels = [n.label for n in nli if n.assumption_id == a.assumption_id
                  and url_of.get(doc_of_passage.get(n.passage_id, "")) in gold_urls]
        ent, con = labels.count("ENTAILMENT"), labels.count("CONTRADICTION")
        nli_only.append("" if not labels else
                        "SUPPORTED" if ent > con else "REFUTED" if con > ent else "UNVERIFIED")
    run.gold_assumption = {
        "gold": [v for _t, v in rec.gold_assumptions],
        "pred": [v.verdict for v in verdicts],
        "nli_only": nli_only,
    }


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
def summarise(runs: list[RecordRun]) -> dict[str, Any]:
    """Compute all metric levels from finished runs."""
    summary: dict[str, Any] = {"n_records": len(runs), "claim_level": {}, "by_case_type": {}}
    gold = [r.record.gold_verdict for r in runs]
    for name in SYSTEM_ORDER:
        if name == "B1":
            pairs = [(r.record.gold_verdict, r.predictions["B1"]) for r in runs
                     if "B1" in r.predictions and r.record.gold_verdict != "UNVERIFIED"]
            if pairs:
                summary["claim_level"]["B1"] = classification_report(
                    [g for g, _ in pairs], [p for _, p in pairs], ("SUPPORTED", "REFUTED"))
            continue
        summary["claim_level"][name] = classification_report(
            gold, [r.predictions[name] for r in runs])

    for rep in summary["claim_level"].values():  # the slides ask for precision and recall too
        classes = list(rep["per_class"].values())
        rep["macro_precision"] = (sum(c["precision"] for c in classes) / len(classes)
                                  if classes else None)
        rep["macro_recall"] = (sum(c["recall"] for c in classes) / len(classes)
                               if classes else None)
    summary["latency_s"] = {
        name: mean([r.latency[name] for r in runs if name in r.latency])
        for name in SYSTEM_ORDER if any(name in r.latency for r in runs)}

    case_types = sorted({r.record.case_type for r in runs if r.record.case_type})
    for ct in case_types:
        subset = [r for r in runs if r.record.case_type == ct]
        summary["by_case_type"][ct] = {
            name: classification_report([r.record.gold_verdict for r in subset],
                                        [r.predictions[name] for r in subset])["accuracy"]
            for name in SYSTEM_ORDER if name != "B1"}
        summary["by_case_type"][ct]["n"] = len(subset)

    k = config.EVAL_RETRIEVAL_K
    pk, rk = [], []
    for r in runs:
        if r.record.gold_evidence_urls:
            p, rc = precision_recall_at_k(r.ranked_urls, r.record.gold_evidence_urls, k)
            pk.append(p)
            rk.append(rc)
    summary["retrieval"] = {"k": k, "n": len(pk), f"precision@{k}": mean(pk),
                            f"recall@{k}": mean(rk)}

    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for r in runs:
        if r.record.gold_independence_groups:
            for key, val in independence_pair_counts(
                    r.base.docs, r.base.clusters, r.record.gold_independence_groups).items():
                counts[key] += val
    total_pairs = sum(counts.values())
    summary["independence"] = {
        **counts, **prf_from_counts(counts),
        # the abstract asks for source-independence detection ACCURACY as well as P / R / F1
        "accuracy": (counts["tp"] + counts["tn"]) / total_pairs if total_pairs else None}

    tier = {"n": 0, "exact": 0, "within_one": 0, "not_retrieved": 0}
    for r in runs:
        if r.record.gold_tiers:
            for key, val in tier_accuracy(r.base.docs, r.base.sources, r.record.gold_tiers).items():
                tier[key] += val
    summary["tier"] = {**tier, "accuracy": tier["exact"] / tier["n"] if tier["n"] else None,
                       "within_one_accuracy": (tier["within_one"] / tier["n"]
                                               if tier["n"] else None)}

    g_true, g_pred, n_true, n_pred, skipped = [], [], [], [], 0
    for r in runs:
        if r.gold_assumption:
            g_true += r.gold_assumption["gold"]
            g_pred += r.gold_assumption["pred"]
            for gold_v, nli_v in zip(r.gold_assumption["gold"], r.gold_assumption["nli_only"],
                                     strict=True):
                if nli_v:
                    n_true.append(gold_v)
                    n_pred.append(nli_v)
                else:
                    skipped += 1
    summary["assumption_level"] = classification_report(g_true, g_pred)
    summary["nli_only_on_gold_evidence"] = {
        **classification_report(n_true, n_pred), "skipped_no_gold_evidence_passage": skipped}
    summary["pipeline_errors"] = sum(1 for r in runs if "errors" in r.base.debug)
    return summary


def config_snapshot() -> dict[str, Any]:
    """JSON-safe copy of config.py (secrets removed) for reproducibility."""
    snap: dict[str, Any] = {}
    for key in dir(config):
        if not key.isupper() or key in SECRET_KEYS:
            continue
        value = getattr(config, key)
        snap[key] = str(value) if isinstance(value, Path) else value
    snap["SYSTEM_CONFIGS"] = {k: v.__dict__ for k, v in SYSTEM_CONFIGS.items()}
    return snap


def _fmt(x: Any) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def results_markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    """Human-readable tables for the report."""
    lines = [f"# ClaimLens evaluation: {meta['dataset']} / {meta['split']}",
             f"Records: {summary['n_records']}  |  seed {config.RANDOM_SEED}  |  "
             f"{meta['timestamp']}",
             "", "## Claim-level (3-class unless noted)", "",
             "| System | n | Accuracy | Macro-P | Macro-R | Macro-F1 | F1 SUP | F1 REF | F1 UNV "
             "| Latency (s/claim) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, rep in summary["claim_level"].items():
        pc = rep["per_class"]
        note = " (SUP/REF only, non-UNVERIFIED gold)" if name == "B1" else ""
        lines.append(f"| {name}{note} | {rep['n']} | {_fmt(rep['accuracy'])} | "
                     f"{_fmt(rep['macro_precision'])} | {_fmt(rep['macro_recall'])} | "
                     f"{_fmt(rep['macro_f1'])} | {_fmt(pc['SUPPORTED']['f1'])} | "
                     f"{_fmt(pc['REFUTED']['f1'])} | "
                     f"{_fmt(pc['UNVERIFIED']['f1']) if name != 'B1' else 'n/a'} | "
                     f"{_fmt(summary['latency_s'].get(name))} |")
    if summary["by_case_type"]:
        lines += ["", "## Accuracy by case type", "", "| Case type | n | " + " | ".join(
            s for s in SYSTEM_ORDER if s != "B1") + " |",
            "|---|---|" + "---|" * (len(SYSTEM_ORDER) - 1)]
        for ct, row in summary["by_case_type"].items():
            lines.append(f"| {ct} | {row['n']} | " + " | ".join(
                _fmt(row[s]) for s in SYSTEM_ORDER if s != "B1") + " |")
    ret, ind = summary["retrieval"], summary["independence"]
    k = ret["k"]
    lines += ["", "## Evidence retrieval", "",
              f"Precision@{k} = {_fmt(ret[f'precision@{k}'])}, Recall@{k} = "
              f"{_fmt(ret[f'recall@{k}'])} over {ret['n']} records with gold evidence.",
              "", "## Source independence (pairwise 'same origin')", "",
              f"Accuracy {_fmt(ind['accuracy'])}, Precision {_fmt(ind['precision'])}, "
              f"Recall {_fmt(ind['recall'])}, "
              f"F1 {_fmt(ind['f1'])} (TP {ind['tp']}, FP {ind['fp']}, FN {ind['fn']}, "
              f"TN {ind['tn']})."]
    tr = summary.get("tier")
    if tr and tr["n"]:
        lines += ["", "## Source tier accuracy (our tier vs the annotated tier)", "",
                  f"Exact {_fmt(tr['accuracy'])}, within one tier "
                  f"{_fmt(tr['within_one_accuracy'])} "
                  f"over {tr['n']} annotated URLs that were retrieved "
                  f"({tr['not_retrieved']} annotated URLs were not retrieved)."]
    al = summary["assumption_level"]
    if al["n"]:
        nl = summary["nli_only_on_gold_evidence"]
        lines += ["", "## Assumption-level (gold assumptions)", "",
                  f"Accuracy {_fmt(al['accuracy'])}, macro-F1 {_fmt(al['macro_f1'])} over "
                  f"{al['n']} assumptions. NLI-only accuracy on gold evidence: "
                  f"{_fmt(nl['accuracy'])} (n={nl['n']}, skipped "
                  f"{nl['skipped_no_gold_evidence_passage']} without a gold-evidence passage)."]
    lines += ["", "## Notes", "",
              "- B1 is a text-only classifier and is not a like-for-like task.",
              "- evidence_strength is an evidence balance, not a calibrated probability.",
              f"- Pipeline stage errors during the run: {summary['pipeline_errors']}."]
    return "\n".join(lines) + "\n"


def write_results(out_dir: Path, runs: list[RecordRun], summary: dict[str, Any],
                  meta: dict[str, Any]) -> None:
    """Write config snapshot, metrics, per-record predictions and the markdown tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.json").write_text(
        json.dumps(config_snapshot(), indent=2, default=str), encoding="utf-8")
    (out_dir / "metrics.json").write_text(
        json.dumps({"meta": meta, **summary}, indent=2), encoding="utf-8")
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for r in runs:
            fh.write(json.dumps({
                "id": r.record.id, "claim": r.record.text, "gold": r.record.gold_verdict,
                "case_type": r.record.case_type, "predictions": r.predictions,
                "explanation": r.base.explanation, "debug": r.base.debug}) + "\n")
    (out_dir / "results.md").write_text(results_markdown(summary, meta), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def evaluate_dataset(records: list[EvalRecord], *, dataset: str, split: str,
                     out_root: Path | None = None, assumption_level: bool = True,
                     b1_path: Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Run every system on `records` and write results/<timestamp>/. Returns (dir, summary)."""
    out_root = out_root or config.RESULTS_DIR
    b1_model = None
    try:
        b1_model = train_b1(b1_path)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("B1 skipped: %s", exc)

    runs: list[RecordRun] = []
    started = time.perf_counter()
    for i, rec in enumerate(records, start=1):
        run = run_systems(rec, b1_model)
        if assumption_level:
            run_gold_assumptions(run)
        runs.append(run)
        logger.info("[%d/%d] %s gold=%s proposed=%s", i, len(records), rec.id, rec.gold_verdict,
                    run.predictions["proposed"])

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {"dataset": dataset, "split": split, "timestamp": stamp, "seed": config.RANDOM_SEED,
            "b1_available": b1_model is not None,
            "runtime_s": round(time.perf_counter() - started, 1)}
    summary = summarise(runs)
    out_dir = out_root / f"{stamp}-{dataset}-{split}"
    write_results(out_dir, runs, summary, meta)
    logger.info("results written to %s", out_dir)
    return out_dir, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ClaimLens evaluation harness")
    parser.add_argument("--dataset", choices=["fever", "self_curated"], default="fever")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only the first N records")
    parser.add_argument("--allow-test", action="store_true",
                        help="required for --split test/all: touch the test split once, at the end")
    parser.add_argument("--no-assumption-level", action="store_true")
    parser.add_argument("--validate-data", action="store_true",
                        help="validate data/self_curated/claims.jsonl and exit")
    args = parser.parse_args(argv)
    config.setup_logging()

    if args.validate_data:
        records = load_self_curated()  # raises with a precise message on the first bad record
        logger.info("OK: %d valid records", len(records))
        return 0
    if args.split in ("test", "all") and not args.allow_test:
        logger.error("refusing to touch the test split without --allow-test (run it ONCE)")
        return 2

    records = load_fever() if args.dataset == "fever" else load_self_curated()
    dev, test = split_records(records)
    chosen = {"dev": dev, "test": test, "all": records}[args.split]
    if args.limit:
        chosen = chosen[: args.limit]
    if not chosen:
        logger.error("no records to evaluate")
        return 1

    config.FEVER_MODE = args.dataset == "fever"  # FEVER restricts retrieval to Wikipedia
    out_dir, _summary = evaluate_dataset(
        chosen, dataset=args.dataset, split=args.split,
        assumption_level=args.dataset == "self_curated" and not args.no_assumption_level)
    sys.stdout.write((out_dir / "results.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
