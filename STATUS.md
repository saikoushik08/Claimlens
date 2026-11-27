# ClaimLens — Build Status

> Source of truth for progress. Update at the end of every session / PR.
> Only call a component "implemented" if it is **Tested** (Master Prompt §14).

## Phase table
Status values: Not started / Stub / Prototype / Tested. "Prototype" = complete code, unit-tested OFFLINE
with fakes; it has not yet been run against the real services or models. A phase becomes **Tested** only
after `python scripts/smoke_live.py` (and, for retrieval / ranking / NLI, a few manual claims) pass.
| # | Phase | Module | Status |
|---|-------|--------|--------|
| 1 | Project setup (env, imports, stubs) | repo | Tested (266 offline tests green, `ruff` clean, pipeline runs, UIs run headless) |
| 2 | Claim extraction / decomposition | `claim_extractor.py` | Prototype |
| 3 | Assumption generation | `assumptions.py` | Prototype |
| 4 | Query generation | `assumptions.py` | Prototype |
| 5 | Evidence retrieval | `retriever.py` | Prototype (Tavily / Fact Check not run live) |
| 6 | Ranking + passage extraction | `ranker.py` | Prototype (real SBERT not run in sandbox) |
| 7 | NLI verification | `nli_verifier.py` | Prototype (real DeBERTa not run in sandbox) |
| 8 | Source reliability | `reliability.py` | Prototype (88 curated domains in `source_tiers.json`) |
| 9 | Source independence | `reliability.py` | Prototype |
| 10 | Evidence aggregation | `aggregator.py` | Prototype |
| 11 | Final verdict | `aggregator.py` | Prototype |
| 12 | Explanation generation | `aggregator.py` | Prototype |
| 13 | Pipeline integration + evaluation | `pipeline.py`, `evaluate.py` | Prototype (no real dataset has been run) |
| 14 | Streamlit UI | `app.py` | Prototype (headless AppTest only) |
| 15 | Final testing + docs | all | In progress (smoke script added; report not written) |

Also: `modules/llm_client.py` (Hugging Face client) - Prototype; `scripts/smoke_live.py` (live check) and
`scripts/make_fever_subset.py` (FEVER subset builder) - Prototype.

### v2 extensions (added ON TOP of the phases above; see `docs/EXTENSIONS.md`)
Nothing in the original spec or `schemas.py` was changed. Same status meaning: "Prototype" = offline-tested only.
| Requirement | Files | Status |
|---|---|---|
| URL as input | `modules/article_fetcher.py` | Prototype (never fetched a real site from the sandbox) |
| Free multi-source news (GDELT + RSS) | `modules/news_sources.py`, `data/news_feeds.json`, `modules/retriever.py` | Prototype (feed URLs unverified; network not reachable from sandbox) |
| Reliability score 0-100 + label per source | `modules/source_scoring.py` | Prototype |
| Investigation loop (strike off, add sub-assumptions, up to N rounds) | `investigation.py`, `prompts/followup_investigation.txt`, `schemas_ext.py` | Prototype (offline stand-ins only) |
| Article passes at >= 70% claims supported (no REFUTED) | `investigation.compute_article_score` | Tested offline (pure function, unit tests) |
| Globe data (source countries, claim places, evidence arcs) | `modules/geo.py`, `data/geo_gazetteer.json` | Prototype |
| Local server + JSON API + saved history | `server.py`, `data/history/` | Prototype (unit-tested; not used with live APIs) |
| "Eye" interface (3D globe, live trail, strike-through claims, tabs, history, sample runs) | `web/index.html`, `web/static/{css,js}/`, vendored globe.gl | Prototype (driven in headless Chromium: desktop + phone layout, no console errors; not seen on real hardware or other browsers) |
| Sample recordings | `scripts/make_demo_recording.py`, `web/demo.json` | Done (clearly labelled SAMPLE DATA; invented content) |
| Original Streamlit UI | `app.py` | Kept, unchanged, still tested |

### v2.1 extensions (from the abstract + slides review; see `docs/REQUIREMENTS_TRACE.md`)
| Addition | Files | Status |
|---|---|---|
| OpenAI-compatible LLM option (Groq, Gemini, OpenRouter, Ollama) + reasoning-tag stripping | `modules/llm_client.py`, `config.py` | Prototype (fake HTTP only) |
| NER step (entity / location / date), off by default | `modules/ner.py`, `modules/assumptions.py` | Prototype (fake tagger only) |
| Model comparison: accuracy, precision, recall, F1 per NLI / SBERT / LLM candidate | `scripts/compare_models.py` | Prototype (fake models only) |
| FEVER evidence-pair builder for the comparison | `scripts/make_nli_pairs.py` | Prototype (tiny fixtures only) |
| Source-independence accuracy, macro precision/recall and per-system latency in the evaluation report; new `no_decomposition` ablation | `evaluate.py` | Prototype |
| Requirements trace and model guide | `docs/REQUIREMENTS_TRACE.md`, `docs/MODEL_GUIDE.md` | Done |

## v2.2 additions (closing the gaps listed in REQUIREMENTS_TRACE section C)
Offline tests for these are in `tests/test_v22_features.py` (13 tests, run with plain asserts in the
build sandbox; the full pytest + ruff run must be repeated on the owner's machine).

| Addition | Files | Status |
|---|---|---|
| Evidence leakage filter (own article, own site, blocked domains) | `modules/leakage.py`, wired in `investigation.py` | Prototype |
| Extractive evidence digest (the "summarisation" step, no LLM text) | `modules/summarizer.py`, wired into `investigation.py` (`debug["evidence_digest"]`) | Prototype |
| Confidence level HIGH / MEDIUM / LOW / N/A per assumption | `modules/confidence.py`, `debug["confidence"]` | Prototype (not yet shown in the web UI) |
| Source-tier accuracy on the curated set | `evaluate.py` (`tier_accuracy`, `source_reliability` validation, report section) | Prototype |
| FEVER fine-tuning of the NLI model (plain torch loop, leakage guard against the eval subset) | `scripts/finetune_nli.py` | Prototype: loop never run |
| "Heard claim" input via the browser's speech recognition | `web/index.html`, `web/static/js/app.js` (Speak button) | Prototype (not tried in a browser) |

## Decisions
| ID | Decision | Choice |
|----|----------|--------|
| D1 | LLM provider | **Hugging Face** (hosted inference via `llm_client.py` only). Model: TBD (`LLM_MODEL`) |
| D2 | SBERT | all-MiniLM-L6-v2 |
| D3 | NLI | cross-encoder/nli-deberta-v3-base |
| D4 | FEVER subset | 1,000 claims, seed 42 |
| D5 | B1 baseline dataset | TBD (e.g. LIAR) |
| D6 | GPU | CPU-only assumed |

Deviations from Master Prompt v2.0: D1 = Hugging Face (`HF_TOKEN`, `LLM_MODEL` in `.env.example`;
`huggingface_hub` added to requirements). `AggregationConfig` lives in `schemas.py`.

## Last session
- Read the abstract PDF and the slides, wrote `docs/REQUIREMENTS_TRACE.md` (20 pipeline items, 7
  evaluation items, 5 deliberate gaps). Everything in the pipeline list is covered in code.
- Gaps found and filled: no NER step (added, optional), no per-model comparison with accuracy /
  precision / recall (added `scripts/compare_models.py`), no independence accuracy (added), LLM only
  via Hugging Face, which gives free accounts no credit (added an OpenAI-compatible option).
- Still open from the documents: FEVER fine-tuning (not done on purpose, see the trace), tier-accuracy
  metric for the curated set, summarisation step and leakage filter (not implemented).
- `pytest -q`: 308 passed (2 live deselected); `ruff check .` clean. `schemas.py` unchanged; no new
  dependencies. Nothing has been run against real services or models.

## Next steps (all need the owner's machine, keys or people)
1. Fill `.env` (HF_TOKEN, LLM_MODEL, TAVILY_API_KEY, optional GOOGLE_FACTCHECK_API_KEY).
2. `python scripts/smoke_live.py` -> fix whatever FAILS -> promote passing phases to Tested here.
2b. `python server.py`, open http://127.0.0.1:8765, run 5-10 real claims/URLs; note wrong or ugly results.
    Check which RSS feeds in `data/news_feeds.json` actually respond; fix or remove dead ones.
2c. Choose models by measurement: build pairs (`scripts/make_nli_pairs.py`), then run
    `scripts/compare_models.py nli|retrieval|llm` (see `docs/MODEL_GUIDE.md`); write the winners into `.env`.
3. `pip freeze` on the team's Python 3.11 venv and commit exact pins to `requirements.txt` (Master Prompt 6).
4. Build the FEVER subset: `python scripts/make_fever_subset.py --input shared_task_dev.jsonl`.
5. Annotate 100-500 self-curated claims (`data/self_curated/README.md`); check with
   `python evaluate.py --validate-data`. Choose the B1 dataset (D5, e.g. LIAR).
6. Tune thresholds on the dev split only, run `evaluate.py`, touch the test split once (`--allow-test`).
7. Write the report section per module; keep wording in sync with the phase table above.

## Blockers / needs from owner
- An LLM: a Groq (or similar) key, or Hugging Face credits, plus a chosen model; Tavily key; Google Fact Check key.
- Hand-annotated self-curated set (cannot be generated honestly by an AI) and the FEVER dev file download.
