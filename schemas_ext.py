"""Extension data types for the v2 features (URL input, investigation loop, article score).

These are ADDITIONS. `schemas.py` (the Master Prompt Section 7 contract) is not modified, and
no frozen module signature changes: the existing pipeline still returns `schemas.FinalResult`.
The types below only wrap it. See docs/EXTENSIONS.md ("Contract addendum") for the
team-approval note.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from schemas import FinalResult

ArticleStatus = Literal["PASS", "FAIL", "NOT_VERIFIED"]


@dataclass
class FetchedArticle:
    """An article downloaded from a URL (see modules/article_fetcher.py)."""

    url: str
    title: str
    text: str
    site_name: Optional[str] = None
    published_date: Optional[str] = None  # ISO date when the page states one
    truncated: bool = False  # True when the text was cut at config.ARTICLE_MAX_CHARS


@dataclass
class SourceScore:
    """Reliability of one evidence document, 0-100, for display (the verdict still uses tiers)."""

    doc_id: str
    domain: str
    tier: int  # 1..4, copied from SourceInfo
    score: int  # 0..100
    label: str  # tier name from data/source_tiers.json, e.g. "Established news"
    reasons: list[str] = field(default_factory=list)


@dataclass
class ArticleScore:
    """Share of the article's claims that are SUPPORTED, against the pass threshold."""

    total_claims: int
    supported: int
    refuted: int
    unverified: int
    supported_percent: float  # 0..100
    threshold_percent: float  # config.ARTICLE_PASS_THRESHOLD * 100
    status: ArticleStatus
    reason: str


@dataclass
class RoundSummary:
    """What one investigation round did."""

    round: int
    new_assumption_ids: list[str] = field(default_factory=list)
    new_query_ids: list[str] = field(default_factory=list)
    new_doc_count: int = 0
    newly_resolved: list[str] = field(default_factory=list)  # assumption ids struck this round
    unresolved: list[str] = field(default_factory=list)  # assumption ids still UNVERIFIED
    verdicts: dict[str, str] = field(default_factory=dict)  # leaf assumption id -> verdict
    supported_percent: float = 0.0
    note: str = ""


@dataclass
class AssumptionNode:
    """Assumption tree entry: a parent that was split into sub-assumptions, or a leaf."""

    assumption_id: str
    claim_id: str
    parent_id: Optional[str] = None
    round_added: int = 1
    round_resolved: Optional[int] = None  # round in which it first became SUPPORTED / REFUTED
    children: list[str] = field(default_factory=list)


@dataclass
class InvestigationResult:
    """Everything the investigation produced; `final` is an ordinary FinalResult."""

    input_text: str
    final: FinalResult
    article_score: ArticleScore
    source_scores: list[SourceScore] = field(default_factory=list)
    rounds: list[RoundSummary] = field(default_factory=list)
    tree: list[AssumptionNode] = field(default_factory=list)
    article: Optional[FetchedArticle] = None
    stop_reason: str = ""
    debug: dict[str, Any] = field(default_factory=dict)


def to_dict(obj: Any) -> Any:
    """JSON-ready plain structure for any dataclass (or list / dict of them)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_dict(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    return obj
