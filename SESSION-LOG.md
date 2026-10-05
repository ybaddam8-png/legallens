# Session log
Newest first. Every entry names the agent.

## 2026-10-05 — Claude Code (Sonnet 5.5) + Yashwanth, CUAD split, normalizer, segmenter, model pin
- Split manifest: scripts/make_cuad_split.py writes data/splits/cuad_split.json (rng_seed 42, revision read from the
  downloaded dir name, asserted d9c4ee0*). 510 contracts by title: 405 train / 51 val / 51 test, 3 seed_contracts held
  out. Strata come from title suffixes (CUAD has no contract-type field); types under 10 contracts pool as "other".
  Two runs give identical sha256. Test split contents were never printed. Manifest is uncommitted.
- normalize_text (stages/ingest) is the single normalizer, returns NormalizedText (domain) with an offset map to raw.
  segment (stages/segment) implements F2 as amended: heading-only fragment joins the next body, short fragments join
  the previous (first joins the next), >350 split at sentences, no-structure docs get overlapping sentence windows,
  single sentence >350 hard-split (stride 300, overlap 50). Recorded in ARCHITECTURE.md.
- Real-data check, first 5 manifest-train contracts: 72, 107, 44, 12, 20 clauses; max clause 350 tokens.
- Model pin: llm_model models/gemini-2.5-flash, fallback models/gemini-2.5-flash-lite; Settings rejects -latest/preview/exp.
- Not done: F2 doc (03_Features_Specification.md) is outside the repo, rules taken from the task text. Whitespace tokens
  undercount wordpieces; TODO has the week-2 check. Nothing committed.

## 2026-10-05 — Claude Code (Sonnet 5.5) + Yashwanth, week-1 skeleton
- Audit of ARCHITECTURE.md/AGENTS.md vs general best practice (skills engineering-standards and genai-project
  not installed, so not skill-sourced). 5 conflicts, 9 gaps fixed in docs: session-end target, config precedence,
  evaluation may build adapters, one priority list, enforceable standards (statements, ruff FIX), replay/cache-key/
  budget/redaction semantics, gold set list + `*_span_raw`, disclaimer/abstain in schema.
- Built: domain (models, ports, errors), config/settings + configs/default.yaml, obs/logging redaction,
  adapters/budget + llm_cache, 4 gold JSON Schemas, 10 smoke seed claims, evaluation/run.py smoke suite
  (schema, counts, mutation check, replay invariants). 21 tests. `make check` green; smoke eval OK.
- CUAD: HF `theatticusproject/cuad-qa` via parquet revision d9c4ee0250ae2eb97bdb5b50773ab14ea62d0631
  (`refs/convert/parquet`; the main revision is script-based and datasets 5.x refuses it). No split manifest.
- Seeds: 3 contracts, 6 supported / 4 unsupported (duration, party, negation, number). Labels drafted by Claude,
  pending Yashwanth's review. Not committed.
- Cut, not stubbed: Gemini/Ollama adapters, pipeline, live eval mode.

## 2026-10-05 — Claude (chat strategist) + Yashwanth
- Brief and architecture agreed. Scope: OCR and legal-guidance (advise) stages kept, both P1.
- Skeleton created, gates pass (ruff, mypy, import-linter, pytest, secrets), pushed as v0.0.0.
- Decisions: Indian Contract Act core + IT Act s.43A corpus; fine-tune on Kaggle; Gemini free tier on public data only; one annotator (Yashwanth) plus a 60-claim double-label subset.

- Seed labels reviewed by Yashwanth + Claude (chat). 008/009 reworded to use the clause's own "you"/"us" (no inferred franchisee). Seeds stay smoke-only.
