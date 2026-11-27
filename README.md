# ClaimLens

Explainable multi-source claim verification for news fact-checking (college mini-project).
Pipeline: claims → assumptions → queries → multi-source retrieval → SBERT ranking → NLI →
source reliability + independence → conflict-aware aggregation → explainable verdict
(`SUPPORTED` / `REFUTED` / `UNVERIFIED`). Not a fake-news text classifier.

Full spec: [`docs/MASTER_PROMPT.pdf`](docs/MASTER_PROMPT.pdf). Progress: [`STATUS.md`](STATUS.md).
**Current state: every module and the v2 extensions are implemented and unit-tested offline ("Prototype"). Nothing has been run against the live APIs / real models yet — run `python scripts/smoke_live.py` after filling `.env`. See `STATUS.md`.**

**v2 (added on top, nothing removed):** paste an article *or a URL*; ClaimLens investigates in rounds (assumptions are struck off as evidence settles, new sub-assumptions follow up open leads), pulls from free news sources (GDELT, RSS) next to Tavily, scores every source 0–100, and reports the share of claims supported (an article passes at ≥ 70% with no refuted claim). New browser interface: `python server.py`. Details: [`docs/EXTENSIONS.md`](docs/EXTENSIONS.md).

## Quick start (Windows PowerShell, Python 3.11 or newer)
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
pip install -r requirements.txt
copy .env.example .env               # then add HF_TOKEN, LLM_MODEL, TAVILY_API_KEY
python -m pytest -q                  # must be green (offline tests, no keys needed)
python scripts\smoke_live.py         # live end-to-end check (needs keys + internet)
python server.py --open              # the "Eye" interface at http://127.0.0.1:8765
streamlit run app.py                 # the original Streamlit UI
python pipeline.py                   # CLI demo
```
macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`, and `cp` instead of `copy`.
Without keys the app still opens and the **Sample runs** button replays recorded demos; real runs need keys.
If the folder is inside OneDrive, pause syncing or copy it elsewhere first (`.venv` has thousands of files).
Open the folder in VS Code, accept the recommended extensions, and select the `.venv` interpreter.

## Models and comparison
`docs/MODEL_GUIDE.md` lists the model to use at each stage, how to connect a free LLM, and how to
compare candidates with accuracy, precision, recall and F1 (`scripts/compare_models.py`).
`docs/REQUIREMENTS_TRACE.md` maps every line of the abstract and slides to the code.

## Layout
`schemas.py` contracts · `config.py` thresholds/env · `pipeline.py` orchestrator · `app.py` Streamlit UI ·
`evaluate.py` · `modules/` (one file per stage) · `prompts/` · `data/` · `tests/fixtures/` (01–09).
v2: `investigation.py` (round loop) · `schemas_ext.py` · `server.py` + `web/` (browser interface) ·
`modules/{article_fetcher,news_sources,source_scoring,geo}.py` · `docs/EXTENSIONS.md`.

## Workflow
- Branch per task `feat/<module>-<desc>`; commits `[module] summary`; PRs need green CI.
- Contract changes (`schemas.py`, signatures) need a `CONTRACT` PR approved by all members.
- AI assistants: read `CLAUDE.md` and `STATUS.md` first.
- Keep `tests/test_pipeline_fixture.py` green; promote a phase to Tested only after the live smoke test passes.
