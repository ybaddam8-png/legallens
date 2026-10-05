# Project: LegalLens

## Stack
Python 3.11 (.venv), FastAPI, Streamlit, HF Transformers, FAISS, SQLite. See ARCHITECTURE.md.

## Current phase
Week 1 of 8: skeleton, domain models, LLM cache and budget guard, gold-set schema, smoke eval.

## Sprint goal
`make check` green and `python -m legallens.evaluation.run --suite smoke --replay` running.

## Project-specific rules
- Work only inside ~/NewProjects/Legallens (capital L). Activate .venv first.
- Read AGENTS.md before any code. Layer rules are enforced by `make check`; never bypass them.
- No LLM calls outside LLMClient + cache + budget guard. Tests never hit the network.
- Never log contract text. Never commit .env.
- Cut order if behind: advise/OCR, UI/export, extra encoders, conflict mapping. Cut means not built, never stubbed.
