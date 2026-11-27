"""Orchestrator ONLY: calls modules in order (Master Prompt Section 8.8). No module logic here.

A stage failure is logged and yields empty output for that stage, which naturally
produces UNVERIFIED. It never crashes the app.
"""
from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any, Callable

import config
from modules.aggregator import (
    aggregate_claims,
    aggregate_evidence,
    generate_explanation,
)
from modules.assumptions import generate_assumptions, generate_queries
from modules.claim_extractor import extract_claims
from modules.nli_verifier import verify_with_nli
from modules.ranker import rank_evidence
from modules.reliability import detect_independence, score_sources
from modules.retriever import retrieve_evidence
from schemas import AggregationConfig, FinalResult

logger = logging.getLogger(__name__)


def _stage(name: str, fn: Callable[[], Any], default: Any, debug: dict[str, Any]) -> Any:
    """Run one stage, record timing, and fall back to `default` on any exception."""
    start = time.perf_counter()
    try:
        out = fn()
    except Exception:  # noqa: BLE001 - a stage must never crash the app
        logger.exception("Stage %s failed; using empty output", name)
        debug.setdefault("errors", []).append(name)
        out = default
    debug.setdefault("timings_s", {})[name] = round(time.perf_counter() - start, 4)
    return out


def verify_claim(
    input_text: str,
    *,
    reference_date: date | None = None,
    cfg: AggregationConfig | None = None,
) -> FinalResult:
    """Run the full verification pipeline on `input_text` and return a FinalResult."""
    dbg: dict[str, Any] = {}
    claims = _stage("extract_claims", lambda: extract_claims(input_text, reference_date), [], dbg)
    assumptions = _stage("generate_assumptions", lambda: generate_assumptions(claims), [], dbg)
    queries = _stage("generate_queries", lambda: generate_queries(assumptions), [], dbg)
    docs = _stage("retrieve_evidence", lambda: retrieve_evidence(queries), [], dbg)
    passages = _stage("rank_evidence", lambda: rank_evidence(assumptions, docs), [], dbg)
    nli = _stage("verify_with_nli", lambda: verify_with_nli(assumptions, passages), [], dbg)
    sources = _stage("score_sources", lambda: score_sources(docs), [], dbg)
    clusters = _stage("detect_independence", lambda: detect_independence(docs), [], dbg)
    a_verdicts = _stage(
        "aggregate_evidence",
        lambda: aggregate_evidence(assumptions, passages, nli, sources, clusters, cfg), [], dbg)
    c_verdicts, final = _stage(
        "aggregate_claims", lambda: aggregate_claims(claims, assumptions, a_verdicts),
        ([], "UNVERIFIED"), dbg)
    explanation = _stage(
        "generate_explanation",
        lambda: generate_explanation({
            "final_verdict": final, "claims": claims, "assumptions": assumptions,
            "docs": docs, "passages": passages, "nli_results": nli, "sources": sources,
            "clusters": clusters, "assumption_verdicts": a_verdicts,
            "claim_verdicts": c_verdicts}),
        "No explanation available.", dbg)
    return FinalResult(
        input_text=input_text, final_verdict=final, claims=claims, assumptions=assumptions,
        queries=queries, docs=docs, passages=passages, nli_results=nli, sources=sources,
        clusters=clusters, assumption_verdicts=a_verdicts, claim_verdicts=c_verdicts,
        explanation=explanation, debug=dbg)


if __name__ == "__main__":
    config.setup_logging()
    res = verify_claim("Company X launched a new AI model in Hyderabad in March 2026.")
    print(res.explanation)  # noqa: T201
    print(res.debug)  # noqa: T201
