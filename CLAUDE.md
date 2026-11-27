# ClaimLens — instructions for AI coding assistants

Explainable multi-source claim verification: CLAIM → EVIDENCE → NLI → reliability/independence
→ conflict-aware verdict (SUPPORTED / REFUTED / UNVERIFIED). Full spec: `docs/MASTER_PROMPT.pdf`
(precedence: Master Prompt → session instructions → chat). `schemas.py` is the source of truth for contracts.

## Session start (always)
1. Read `STATUS.md` (phase table, last session, next task, blockers).
2. Work on ONE module / task per session. Do not jump ahead.

## Non-negotiable rules
- Never change `schemas.py` fields or the frozen function signatures. If needed, write a
  CONTRACT CHANGE REQUEST (what / why / affected modules) instead of code.
- This is NOT a fake-news text classifier. Lack of evidence ≠ false; UNVERIFIED is valid.
- NLI is one signal; SBERT similarity only ranks; ONLY `aggregator.py` decides verdicts. No majority voting.
- Only the frozen stack (see `requirements.txt` / Master Prompt §6). No Docker, DBs, queues, new libs.
- No secrets in code: `.env` + `config.py`. Thresholds only in `config.py`, prompts only in `prompts/`,
  domain tiers only in `data/source_tiers.json`.
- Modules join data by IDs only and never mutate inputs. External calls: try/except, log, degrade to empty.
- Use `logging`, not `print` (except `__main__` demos). Type hints, small functions, docstrings.
- Explanations are templated from real fields, never free-form LLM text.
- Never claim a component works until tested. Label: Not started / Stub / Prototype / Tested.

## Before finishing ANY task
- `ruff check .` and `pytest -q` are green (incl. `tests/test_pipeline_fixture.py`).
- Update the phase table + "Last session" in `STATUS.md` honestly.
- Commit style: `[module] imperative summary`; branch `feat/<module>-<desc>`.
