"""Central configuration: paths, thresholds, model names, env loading, logging.

Constants and thresholds live ONLY here (Master Prompt Section 13).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

try:  # python-dotenv is in the frozen stack; tolerate its absence in bare CI
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_a: object, **_k: object) -> bool:  # type: ignore[misc]
        return False

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

# ----- paths -----
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
SELF_CURATED_DIR = DATA_DIR / "self_curated"
FEVER_DIR = DATA_DIR / "fever"
SOURCE_TIERS_PATH = DATA_DIR / "source_tiers.json"
HISTORY_DIR = DATA_DIR / "history"  # v2: saved web investigations (gitignored)
PROMPTS_DIR = ROOT_DIR / "prompts"
FIXTURES_DIR = ROOT_DIR / "tests" / "fixtures"
RESULTS_DIR = ROOT_DIR / "results"

# ----- secrets / env (never hard-code; set in .env) -----
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
GOOGLE_FACTCHECK_API_KEY = os.getenv("GOOGLE_FACTCHECK_API_KEY", "")
HF_TOKEN = os.getenv("HF_TOKEN", "")  # Decision D1: LLM via Hugging Face
LLM_MODEL = os.getenv("LLM_MODEL", "")  # e.g. an instruct model available on HF
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ----- models (Decisions D2, D3) -----
SBERT_MODEL = os.getenv("SBERT_MODEL", "all-MiniLM-L6-v2")  # env override: model comparison
NLI_MODEL = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-base")  # env override
NLI_MAX_TOKENS = 512
NLI_BATCH_SIZE = 16

# ----- LLM call behaviour (llm_client.py) -----
LLM_TEMPERATURE = 0.0
LLM_TIMEOUT_SECONDS = 60
LLM_MAX_RETRIES = 2
LLM_BACKOFF_SECONDS = 2.0

# ----- claim / query limits -----
MAX_CLAIMS = 10
CLAIM_INPUT_MAX_CHARS = 6000  # longer inputs are truncated before extraction
CLAIM_MIN_WORDS = 3  # shorter fragments are not checkable claims
CLAIM_LLM_MAX_TOKENS = 1200
MAX_QUERIES_PER_ASSUMPTION = 4
MAX_ASSUMPTIONS_PER_CLAIM = 6
ASSUMPTION_MIN_WORDS = 3
ASSUMPTION_LLM_MAX_TOKENS = 900
QUERY_LLM_MAX_TOKENS = 500
# Queries must be neutral: reject words that presuppose a verdict (Master Prompt 8.2).
BIASED_QUERY_WORDS = (
    "hoax", "fake", "false", "confirmed", "debunked", "myth", "rumor", "rumour", "scam",
    "lie", "lies", "misinformation", "disinformation", "proven", "proof", "truth",
)

# ----- retrieval -----
MAX_RESULTS_PER_QUERY = 5
FEVER_ALLOWED_DOMAINS = ["en.wikipedia.org"]
FEVER_MODE = os.getenv("FEVER_MODE", "0") == "1"  # restricts Tavily to FEVER_ALLOWED_DOMAINS
CACHE_ENABLED = os.getenv("CACHE_ENABLED", "1") != "0"
RETRIEVAL_MAX_RETRIES = 2
RETRIEVAL_BACKOFF_SECONDS = 1.5
RETRIEVAL_WORKERS = 4
REQUEST_TIMEOUT_SECONDS = 20
TAVILY_SEARCH_DEPTH = "basic"
TAVILY_INCLUDE_RAW_CONTENT = True  # full page text gives the ranker real passages
DOC_MAX_CHARS = 8000  # longer documents are truncated
MIN_DOC_CHARS = 40  # shorter results carry no usable evidence
GOOGLE_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

# ----- ranking -----
TOP_K_PASSAGES = 5
MIN_RELEVANCE = 0.30
PASSAGE_WINDOW_SENTENCES = 3  # passages are windows of 1-3 consecutive sentences
PASSAGE_STRIDE = 2  # window step (overlap of one sentence)
PASSAGE_MAX_CHARS = 700
MIN_PASSAGE_CHARS = 30
MAX_PASSAGES_PER_DOC = 2  # per assumption; stops one long page from filling top_k
SBERT_BATCH_SIZE = 32

# ----- reliability (tier data itself lives in data/source_tiers.json) -----
DEFAULT_TIER = 4  # tier for unknown domains
FACT_CHECK_DEFAULT_TIER = 3  # Google Fact Check records without a domain rule
# Fallback weights, used ONLY if data/source_tiers.json is unreadable or lacks a tier weight.
FALLBACK_TIER_WEIGHTS = {1: 1.0, 2: 0.8, 3: 0.9, 4: 0.3}

# ----- independence (MinHash) -----
SHINGLE_SIZE = 5
MINHASH_PERMUTATIONS = 128
JACCARD_THRESHOLD = 0.6

# ----- aggregation (tuned on the dev split only) -----
MIN_EVIDENCE = 0.40
DECISION_RATIO = 0.70
CLUSTER_COPY_BONUS = 0.0

# ----- evaluation -----
FEVER_SUBSET_SIZE = 1000
RANDOM_SEED = 42
FEVER_SUBSET_PATH = FEVER_DIR / "fever_subset.jsonl"  # written by scripts/make_fever_subset.py
SELF_CURATED_PATH = SELF_CURATED_DIR / "claims.jsonl"  # annotated by the team (see its README)
# Decision D5 (LIAR train.tsv); override with the B1_TRAIN_PATH environment variable
B1_TRAIN_PATH = Path(os.getenv("B1_TRAIN_PATH", str(DATA_DIR / "liar" / "train.tsv")))
B1_MAX_FEATURES = 50000
EVAL_DEV_FRACTION = 0.4  # dev/test split: thresholds tuned on dev only, test touched once
EVAL_RETRIEVAL_K = 5  # k for Precision@k / Recall@k
B2_WINDOWS_PER_DOC = 1  # B2 has no ranking: it reads the first N windows of each document


# =========================================================================== #
# v2 EXTENSIONS (additive; nothing above this line was changed by them).
# See docs/EXTENSIONS.md. All thresholds for the new features live here.
# =========================================================================== #

# ----- URL input (modules/article_fetcher.py) -----
ARTICLE_FETCH_TIMEOUT_SECONDS = 15
ARTICLE_FETCH_MAX_BYTES = 2_000_000  # larger pages are cut off while downloading
ARTICLE_FETCH_MAX_REDIRECTS = 5
ARTICLE_MAX_CHARS = 30000  # extracted text kept for display; the claim extractor reads only
#                            the first CLAIM_INPUT_MAX_CHARS of it
ARTICLE_MIN_PARAGRAPH_CHARS = 40  # shorter paragraphs are treated as page furniture
ARTICLE_MIN_TEXT_CHARS = 200  # less than this = "could not find an article"
ARTICLE_USER_AGENT = "ClaimLensBot/2.0 (+research prototype; contact via repository)"

# ----- free multi-source news (modules/news_sources.py) -----
NEWS_SOURCES_ENABLED = os.getenv("NEWS_SOURCES_ENABLED", "1") != "0"
GDELT_ENABLED = os.getenv("GDELT_ENABLED", "1") != "0"
RSS_ENABLED = os.getenv("RSS_ENABLED", "1") != "0"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_MAX_RECORDS = 10  # GDELT allows up to 250 per call
GDELT_TIMESPAN = "3m"  # GDELT keeps the last 3 months searchable
GDELT_MIN_INTERVAL_SECONDS = 5.0  # polite spacing between calls (GDELT throttles bursts)
GDELT_FETCH_TEXT_TOP = 3  # GDELT returns titles only; fetch the body of the first N hits
GDELT_MAX_TERMS = 5  # key terms per GDELT query
GDELT_QUERY_KINDS = ("keyword",)  # only these query kinds go to GDELT (calls are rate-limited)
NEWS_FEEDS_PATH = DATA_DIR / "news_feeds.json"
RSS_CACHE_TTL_SECONDS = 900  # feeds are re-read at most every 15 minutes
RSS_FEED_WORKERS = 8
RSS_MIN_TERM_MATCHES = 2  # an item must contain at least this many query key terms
RSS_MAX_ITEMS_PER_QUERY = 3
RSS_MAX_BYTES = 2_000_000
NEWS_MIN_TERM_CHARS = 3

# ----- source reliability score shown to the user (modules/source_scoring.py) -----
SOURCE_SCORE_INSECURE_PENALTY = 3  # points removed for plain http:// URLs

# ----- investigation loop (investigation.py) -----
INVESTIGATION_MAX_ROUNDS = 3  # round 1 = the normal pipeline; later rounds follow up leads
INVESTIGATION_MAX_SUBASSUMPTIONS = 3  # per unresolved assumption per round
INVESTIGATION_MAX_FOLLOWUP_QUERIES = 3  # per unresolved assumption per round
INVESTIGATION_LLM_MAX_TOKENS = 700
ARTICLE_PASS_THRESHOLD = 0.70  # share of claims that must be SUPPORTED for the article to pass

# ----- local web server + "Eye" interface (server.py, web/) -----
SERVER_HOST = os.getenv("SERVER_HOST", "127.0.0.1")  # keep local; there is no login
SERVER_PORT = int(os.getenv("SERVER_PORT", "8765"))
SERVER_MAX_BODY_BYTES = 200_000
WEB_DIR = ROOT_DIR / "web"
GAZETTEER_PATH = DATA_DIR / "geo_gazetteer.json"  # display-only coordinates for the globe


# ----- web interface limits (server.py) -----
WEB_MAX_INPUT_CHARS = 20000
WEB_MAX_ROUNDS = 5  # upper bound the interface may ask for
WEB_MAX_JOBS_IN_MEMORY = 40
WEB_HISTORY_LIMIT = 200  # saved investigations kept on disk (oldest are removed)


def setup_logging() -> None:
    """Configure stdlib logging once for the whole app."""
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


# =========================================================================== #
# v2.1 ADDITIONS (from the abstract + slides review; additive, defaults unchanged)
# =========================================================================== #

# ----- optional OpenAI-compatible LLM endpoint (Groq, Gemini, OpenRouter, local Ollama ...) -----
# Leave LLM_BASE_URL empty to keep using Hugging Face (Decision D1). When it is set, llm_client
# sends the same chat request to "<LLM_BASE_URL>/chat/completions" with LLM_API_KEY instead.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_RETRY_AFTER_MAX_SECONDS = 30.0  # longest pause we honour from a 429 Retry-After header

# ----- NER step of the input stage (slide 10: "NER: entity, action, date, location") -----
NER_ENABLED = os.getenv("NER_ENABLED", "0") == "1"  # off by default: needs a ~430 MB model download
NER_MODEL = os.getenv("NER_MODEL", "dslim/bert-base-NER")
NER_MIN_SCORE = 0.80  # entities below this confidence are ignored

# ----- model comparison (scripts/compare_models.py) -----
NLI_PAIRS_PATH = FEVER_DIR / "nli_pairs.jsonl"  # written by scripts/make_nli_pairs.py
MODEL_COMPARE_DIR = RESULTS_DIR / "model_comparison"
COMPARE_DISTRACTORS = 49  # retrieval comparison: wrong sentences mixed in with the gold ones


# ----- v2.2 additions (leakage filter, evidence digest, confidence label, NLI fine-tuning) -----
LEAKAGE_FILTER_ENABLED = True  # drop evidence that is the input article itself (self-citation)
LEAKAGE_DROP_SAME_DOMAIN = True  # also drop evidence from the input article's own site
LEAKAGE_BLOCKED_DOMAINS: tuple[str, ...] = ()  # e.g. the fact-checker a test claim came from
DIGEST_MAX_ITEMS = 3  # evidence digest: at most this many passages per assumption
DIGEST_MAX_CHARS = 240  # evidence digest: each quoted passage is cut to this length
CONFIDENCE_HIGH_STRENGTH = 0.80  # evidence_strength at or above this ...
CONFIDENCE_MEDIUM_STRENGTH = 0.50  # ... or this, with enough independent sources
CONFIDENCE_MIN_INDEPENDENT_FOR_HIGH = 2  # HIGH needs at least this many independent sources
FINETUNE_OUTPUT_DIR = ROOT_DIR / "models" / "nli-finetuned"
FINETUNE_EPOCHS = 1
FINETUNE_BATCH_SIZE = 8
FINETUNE_LEARNING_RATE = 2e-5
FINETUNE_HOLDOUT_FRACTION = 0.1  # share of training pairs kept back to check the tuned model
