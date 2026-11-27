"""Data contracts for ClaimLens (Master Prompt Section 7).

Every module imports these types. Never redefine, rename, add or remove fields
without a CONTRACT CHANGE REQUEST (all 5 members must approve).
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import config

Verdict = Literal["SUPPORTED", "REFUTED", "UNVERIFIED"]
NLILabel = Literal["ENTAILMENT", "CONTRADICTION", "NEUTRAL"]
QueryKind = Literal["keyword", "natural", "official", "fact_check"]
SourceKind = Literal["web", "fact_check"]


@dataclass
class Claim:
    claim_id: str  # c1, c2 ...
    text: str
    original_span: str = ""


@dataclass
class Assumption:
    assumption_id: str  # c1.a1 ...
    claim_id: str
    text: str  # standalone sentence; becomes the NLI hypothesis
    entity: Optional[str] = None
    action: Optional[str] = None
    object: Optional[str] = None
    date: Optional[str] = None
    location: Optional[str] = None


@dataclass
class Query:
    query_id: str  # c1.a1.q1 ...
    assumption_id: str
    text: str
    kind: QueryKind = "keyword"
    include_domains: list[str] = field(default_factory=list)


@dataclass
class EvidenceDoc:
    doc_id: str  # first 12 hex chars of SHA-1 of canonical URL
    url: str
    title: str
    domain: str
    text: str
    source_kind: SourceKind = "web"
    retrieved_by: list[str] = field(default_factory=list)  # query_ids
    assumption_ids: list[str] = field(default_factory=list)
    published_date: Optional[str] = None
    fact_check_rating: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Passage:
    passage_id: str  # <doc_id>#<n>
    doc_id: str
    assumption_id: str
    text: str
    relevance: float


@dataclass
class NLIResult:
    passage_id: str
    assumption_id: str
    label: NLILabel
    p_entailment: float
    p_contradiction: float
    p_neutral: float


@dataclass
class SourceInfo:
    doc_id: str
    domain: str
    tier: int  # 1..4
    weight: float
    reason: str


@dataclass
class IndependenceCluster:
    cluster_id: str
    doc_ids: list[str]
    representative_doc_id: str
    reason: str


@dataclass
class EvidenceUsed:
    passage_id: str
    doc_id: str
    label: NLILabel
    contribution: float
    cluster_id: str


@dataclass
class AssumptionVerdict:
    assumption_id: str
    verdict: Verdict
    support_score: float
    refute_score: float
    evidence_strength: float  # evidence balance only; NOT a calibrated probability
    used_evidence: list[EvidenceUsed] = field(default_factory=list)
    reason_code: str = ""
    explanation: str = ""


@dataclass
class ClaimVerdict:
    claim_id: str
    verdict: Verdict
    assumption_ids: list[str] = field(default_factory=list)


@dataclass
class FinalResult:
    input_text: str
    final_verdict: Verdict
    claims: list[Claim] = field(default_factory=list)
    assumptions: list[Assumption] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    docs: list[EvidenceDoc] = field(default_factory=list)
    passages: list[Passage] = field(default_factory=list)
    nli_results: list[NLIResult] = field(default_factory=list)
    sources: list[SourceInfo] = field(default_factory=list)
    clusters: list[IndependenceCluster] = field(default_factory=list)
    assumption_verdicts: list[AssumptionVerdict] = field(default_factory=list)
    claim_verdicts: list[ClaimVerdict] = field(default_factory=list)
    explanation: str = ""
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class AggregationConfig:
    """Aggregation thresholds (Section 9) and ablation switches.

    Defaults come from config.py, so thresholds live in exactly one place.
    """

    min_evidence: float = config.MIN_EVIDENCE
    decision_ratio: float = config.DECISION_RATIO
    cluster_copy_bonus: float = config.CLUSTER_COPY_BONUS
    use_reliability: bool = True  # False -> all weights 1.0
    use_independence: bool = True  # False -> every doc its own cluster
    conflict_aware: bool = True  # False -> simple majority vote of NLI labels


# --------------------------------------------------------------------------- #
# Helpers (not part of the contract fields; safe utilities shared by modules)
# --------------------------------------------------------------------------- #
def canonical_url(url: str) -> str:
    """Lower-case host, drop utm_* params, drop fragment, drop trailing slash."""
    parts = urlsplit(url.strip())
    query = urlencode(
        [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    )
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def make_doc_id(url: str) -> str:
    """doc_id = first 12 hex chars of SHA-1 of the canonical URL."""
    return hashlib.sha1(canonical_url(url).encode("utf-8")).hexdigest()[:12]


_ID_PATTERNS = {
    "claim": re.compile(r"^c\d+$"),
    "assumption": re.compile(r"^c\d+\.a\d+$"),
    "query": re.compile(r"^c\d+\.a\d+\.q\d+$"),
    "passage": re.compile(r"^[0-9a-f]{12}#\d+$"),
}


def is_valid_id(kind: str, value: str) -> bool:
    """Check an ID against the Section 7 format rules."""
    return bool(_ID_PATTERNS[kind].match(value))


T = TypeVar("T")


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Rebuild a schema dataclass (including nested lists) from a plain dict."""
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):  # type: ignore[arg-type]
        if f.name not in data:
            continue
        value = data[f.name]
        hint = hints[f.name]
        origin = typing.get_origin(hint)
        if origin in (typing.Union, types.UnionType):
            args = [a for a in typing.get_args(hint) if a is not type(None)]
            hint = args[0] if args else hint
            origin = typing.get_origin(hint)
        if origin is list and isinstance(value, list):
            (inner,) = typing.get_args(hint) or (None,)
            if inner is not None and dataclasses.is_dataclass(inner):
                value = [from_dict(inner, v) for v in value]
        kwargs[f.name] = value
    return cls(**kwargs)
