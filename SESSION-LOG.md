# Session log
Newest first. Every entry names the agent.

## 2026-10-31 — Claude Code (Sonnet 5.5) + Yashwanth, fp16 checkpoint dtype fix
- Bug: on Kaggle, transformers 5.x keeps the checkpoint dtype, so microsoft/deberta-v3-base loaded in fp16 and
  GradScaler raised "Attempting to unscale FP16 gradients" at the first step. legal-bert has an fp32 checkpoint.
- Fix: build_state casts `model = model.float()` right after from_pretrained, before `.to(device)` and the optimizer.
  Seed order unchanged; no dtype kwarg (name differs across versions).
- Test: fake from_pretrained returning a half-precision Linear; model and optimizer params are all float32.
- `make check` green (77 tests), `ruff check scripts` clean, script 212 lines. Not committed.

## 2026-10-11 — Claude Code (Sonnet 5.5) + Yashwanth, harden train_classifier.py
- Trainer: val_probs_epoch{n}.npy saved right after each epoch's predict; val_probs.npy saved right after fit, before
  run.json is built. Data hashes come from train.jsonl, val.jsonl, categories.json directly (hashed first, so a missing
  file fails before training); MANIFEST.txt is no longer read or mentioned. run.json: history (epoch, train_loss,
  val micro-F1@0.5), best_epoch + rule, resolved Hub sha as `revision`, data_sha256 (replaces data_manifest_sha256),
  `reconstructed: false`. New seams: resolve_revision, write_run. Seeds moved into build_state, same order as before
  (random, numpy, torch, then tokenizer/model; shuffle rng per epoch), so seed-42 runs stay comparable. 209 lines.
- eval_val_probs.py --all-epochs: one line per epoch (macro-F1 headline, micro-F1), sorted numerically, with a note that
  it is for the learning-curve figure only; the reported epoch stays the best-by-progress-signal val_probs.npy.
  After a crash before run.json the evaluator still needs --name.
- Tests: 11 trainer (no MANIFEST, run.json fields, epoch files, failure while building/writing run.json keeps
  val_probs.npy, seed call order) and 5 evaluator, no network/GPU. CPU smoke through real main()/build_state() (tiny random
  BERT, 64+64 synthetic rows, 2 epochs, revision stubbed): all four outputs written, eval --all-epochs read them.
  Not exercised: Hub lookup, fp16/GPU path. Smoke data deleted. Nothing committed.

## 2026-10-05 — Claude Code (Sonnet 5.5) + Yashwanth, Kaggle fine-tuning kit
- scripts/export_kaggle_data.py -> data/kaggle/ (gitignored): train 21,568 rows (shared downsample_zero, config seed),
  val 3,425 natural, categories.json, MANIFEST.txt with sha256; two runs identical. Test split never read or exported.
- scripts/train_classifier.py: self-contained (199 lines, no legallens imports); BCE with pos_weight clipped at 50,
  fp16 + --no-fp16, best epoch by val micro-F1@0.5 (progress signal only), writes val_probs.npy and run.json (Hub
  revision sha, versions, manifest hashes). Smoke-run on CPU with a tiny random BERT: ran end to end. fp16/GPU path
  not exercised locally.
- scripts/eval_val_probs.py: tunes thresholds with the existing rule and writes results/<name>_val.csv in the baseline
  format. val_report/write_report moved into stages/classify/thresholds.py and the baseline now uses them; baseline
  CSV hash unchanged.
- Wordpiece anomaly: the top 3 train clauses (5,075 / 3,615 / 3,136 wordpieces) are 70-84% dash characters in runs of
  84-114 (rules/table borders), 24%/24%/9% letters. 664 of 35,520 train clauses hold a 20+ single-character run.
  normalize_text and segmenter untouched; TODO has a collapse-rule decision.
- Tests: export counts/no test contracts, eval on synthetic probs, trainer args and pos_weight clipping. Nothing committed.

## 2026-10-05 — Claude Code (Sonnet 5.5) + Yashwanth, CUAD clause data + TF-IDF baseline
- prep: stages/classify/prep_cuad.py (pure labeling, category parser, shared `downsample_zero`) and scripts/prep_cuad.py
  (read CUAD for train+val titles only, normalize, segment, label). Layer rules forced the split: stages cannot import
  each other. 41 categories found. data/processed/{train,val}.jsonl: train 35,520 clauses (405 contracts), val 3,425
  (51). No test file built or read. Two runs give identical sha256; cuad_split.json hash unchanged (617226de...).
- Answer spans: 11,790 labeled >= 1 clause, 103 none (0.9%, under the 10% flag). Worst: Source Code Escrow 7.1% of 56,
  Unlimited/All-You-Can-Eat-License 6.9% of 29, Revenue/Profit Sharing 3.5%, Change Of Control 2.5%, Insurance 2.2%.
- Wordpieces (legal-bert tokenizer only, revision pinned in configs/models.lock.yaml, first network use): train p50 77,
  p90 294, p99 469, max 5075; 5.81% > 384, 0.43% > 512. Rule fired: classifier training uses max_len=512.
- Baseline (TF-IDF + per-class LR, train downsampled 35,520 -> 21,568): val macro-F1 0.579 (40 classes with a val
  positive), 0.672 (33 tuned classes), micro 0.689; results/baseline_val.csv. Thresholds tuned and scored on val, so
  optimistic. 8 classes have < 5 val positives (fixed 0.5); No-Solicit Of Customers has none.
- Added random_seed (42) to config; data/processed/ gitignored. Nothing committed.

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

## 2026-12-15 — Claude Code (Sonnet 5.5) + Yashwanth, IT Act and SPDI regs corpus
- Extractor (scripts/extract_sections.py, 139 -> 184 lines): layout flags `--dash`, `--drop`, `--stop-at`; heads whose title wraps onto the next line are joined (fixes `[72A. 5` and `73. ... 2`, which otherwise let the 72A block swallow s.73); CHAPTER lines stop a block; MARK_RE accepts an en dash; report adds `block ends at head` and `line-end hyphen join`. Contract Act output unchanged: ica_1872.jsonl sha256 fe378735c37afe8844352975fa04d2dc900ae88f3c71c5a84fea00dfaca23e08, raw/ica_1872.txt sha256 a8309246be9309f67edc47826a3cc9ad3962f01c0c5f7ca7cd95f91983f6df81 (regenerated in scratchpad, byte-identical; the old and new reports also diff clean).
- Added: data/regs/it_act_2000.jsonl (10A, 43A, 72A; in_force_from 2009-10-27 from each "Ins." footnote), data/regs/spdi_2011.jsonl (rules 3-8; in_force_from 2011-04-11 printed notification date), raw/*.txt, two SOURCES.md rows with the DPDP status note. SPDI primary = PRS copy (artefact counts: junk lines 6 vs WIPO 7, hyphen joins 0 vs 1, 0 content differences). Tests: tests/unit/test_extract_sections.py (12).
- CORPUS FREEZE: data/regs/chunks.jsonl sha256 7f6e5452d5ad4d234b6a62c88d7993a60cacf7aecdd87d8fbe114e4c36427795 (35 chunks: ICA 23, IT Act 3, SPDI 9). SUPERSEDED: 43375cce2d1c2dd8651ca5016b94ab5a47343c5c21b5f6613e53158fb4cd3c4f (ICA only, 23 chunks). Index: faiss e15369dadcaa7136134894b704e1d7ad88e814e53cfd79f747a7712b8684a6c3, bm25 bb37665f8bf5504e11aec0e5f52fea84ebc0a85ef98ce0f120c4b69752d42b02.
- Not verified: the text against the Gazette (both SPDI copies share the same text-layer artefacts), licences, India Code page URL as download source, DPDP s.44(2) commencement. No retrieval queries run. Nothing committed.
