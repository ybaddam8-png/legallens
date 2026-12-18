# Architecture

## Stack
| Layer | Choice |
|---|---|
| Runtime | Python 3.11, venv + pip, pinned in requirements.lock |
| Backend | FastAPI, in-process background jobs, /v1 API |
| Frontend | Streamlit, HTTP client of the API only (cut-first) |
| Models | legal-bert-base-uncased (classify), deberta-v3-base (comparator), bge-small (embed), bge-reranker-base, DeBERTa-v3 mnli-fever-anli (NLI); revisions pinned in configs/models.lock.yaml |
| LLM | Gemini free tier or Ollama, behind the LLMClient port |
| Ingest | pdfplumber, python-docx, ocrmypdf + Tesseract (only when no text layer) |
| Retrieval | rank_bm25 + FAISS IndexFlatIP, RRF, cross-encoder rerank |
| Storage | SQLite + files (FAISS, BM25 pickle, LLM cache) |
| Hosting | Local only. Fine-tuning on Kaggle |

## Folder structure
```
src/legallens/
  config/      typed settings (YAML + .env)
  obs/         structlog JSON logging, redaction
  domain/      models.py (pydantic schemas), ports.py (Protocols), errors.py
  stages/      ingest segment classify summarize claims retrieve mapping verify advise
  adapters/    gemini_client ollama_client llm_cache budget nli_hf embed_bge rerank_bge ocr_tesseract store_sqlite
  pipeline/    llm.py (only place a live LLM client is built); run.py (analyze_contract) and jobs.py: designed, not built
  api/         main.py routes_v1.py schemas.py
  ui/          app.py
  evaluation/  classify summarize retrieval verify advise run
configs/       default.yaml, models.lock.yaml, prompts/*.txt
data/          cuad/ (ignored), regs/, gold/ (schema/, seed/ smoke-only), splits/ (committed)
tests/         unit/ integration/ fixtures/
scripts/       check_file_lengths.py, no_secrets.sh, make_cuad_split.py, prep_cuad.py, wordpiece_check.py, baseline_tfidf.py, export_kaggle_data.py, train_classifier.py, eval_val_probs.py
```

## Layer rules (enforced by import-linter)
ui -> api | evaluation -> pipeline -> stages | adapters -> domain -> config | obs
- Stages import domain only, never each other.
- Adapters implement ports defined in domain.
- Only pipeline wires stages to adapters; evaluation may construct adapters (replay LLM stack).
- ui never imports stages, adapters or pipeline.

## Config
configs/default.yaml holds defaults; LEGALLENS_* env vars override; .env holds GEMINI_API_KEY and optional overrides.
Precedence: init args > env > .env > YAML. Model revisions go in configs/models.lock.yaml, created with the first model download.
Gemini models are pinned to concrete names (`models/gemini-2.5-flash`, fallback `models/gemini-2.5-flash-lite`); `*-latest` aliases and preview models are rejected because they break cache reproducibility.

## Priorities
P0 core pipeline (ingest..verify). P1 advise, OCR. Cut-first if behind: advise/OCR, UI/export, extra encoders, conflict mapping.
Conflict mapping cut 2026-12-18: verifier unsupported precision 0.284 on eval; flags would be mostly false.

## Key files
- domain/models.py: Clause, Claim, Verdict (supported/unsupported/abstain), Finding, Job, AnalysisResult
  (schema_version, disclaimer), LLMRequest/LLMResponse. Text fields repr=False.
- domain/ports.py: LLMClient, NLIModel, Embedder, Reranker, OCREngine
- pipeline/run.py: the single analyze_contract() for API and eval; designed, not built (no end-to-end pipeline exists)
- adapters/budget.py: BudgetGuard (per-job + daily call ceilings, SQLite); adapters/llm_cache.py: LLMCache + CachedLLM,
  key sha256 of canonical JSON {prompt, model, params}; no inner client = replay-only
- stages/verify/: windows, verifier (max entailment/contradiction over evidence windows), tuning, metrics; regeneration loop in stages/regenerate/ (below). Thresholds are NOT in config: only configs/verifier_thresholds.json, written once by scripts/tune_verifier.py from the dev claims file; the verifier refuses to run without it

## Normalizer and segmenter (F2)
- `stages/ingest/normalize.py: normalize_text(raw) -> NormalizedText` is the only normalizer; PDF, DOCX, TXT and OCR all pass through it. `offsets[i]` is the raw index of canonical char i; `to_raw(span)` maps back.
- `stages/segment/segment.py: segment(canonical) -> tuple[Clause, ...]`, spans in canonical offsets. Boundaries: blank lines, and line-start numbering (`1.`, `1.1`, `(a)`, Article/Section N) or all-caps heading lines that follow sentence-final punctuation or a heading. Single newlines are whitespace (CUAD is hard-wrapped).
- Fragments under 15 tokens merge into the previous segment (the first one joins the next). Deviation from F2: a heading-only fragment merges into the following body, so a heading is never glued to the clause above. Segments over 350 tokens split at sentence boundaries; a document with no structure gets overlapping sentence windows.
- Addition to F2.4: a single sentence over 350 tokens is hard-split into token windows (stride 300, overlap 50) so the 350 limit always holds. Tokens are whitespace tokens and undercount wordpieces (see TODO.md).

## CUAD split
data/splits/cuad_split.json is the only split: 80/10/10 by contract (id = CUAD title), `rng_seed` recorded, strata from title suffixes (not CUAD's official types), 3 `seed_contracts` held out. HF's "test" file is not our test split; always use the manifest. Regenerate with `python scripts/make_cuad_split.py`.

## Classifier data (CUAD)
- `scripts/prep_cuad.py` writes data/processed/{train,val}.jsonl (gitignored; contract id, clause id, canonical span, 41-d label vector; no text, no test file). A clause carries a category when an answer span overlaps its raw span by >= 50% of the answer's length; labeling is pure code in `stages/classify/prep_cuad.py`, the script wires normalize and segment (stages never import each other).
- `downsample_zero` (stages/classify/prep_cuad.py) is the single 3:1 all-zero downsample, train only, seeded by `random_seed`; classifier training reuses it with the same seed. Val stays natural.
- Wordpieces (legal-bert tokenizer, revision pinned in configs/models.lock.yaml): 5.81% of train clauses exceed 384 and 0.43% exceed 512, so classifier training uses max_len=512.
- Kaggle fine-tuning: `scripts/export_kaggle_data.py` writes data/kaggle/ (gitignored: train downsampled 3:1, val natural, MANIFEST.txt with sha256) and `scripts/train_classifier.py` (self-contained, no legallens imports; hashes train/val/categories directly, never reads MANIFEST.txt) trains and writes only val probabilities (val_probs_epoch{n}.npy per epoch as computed, val_probs.npy = best epoch by the micro-F1@0.5 progress signal, both before run.json) plus run.json (per-epoch loss and signal, chosen epoch, resolved Hub sha, `reconstructed: false`). Thresholds and metrics are computed locally by `scripts/eval_val_probs.py` (`--all-epochs` also prints macro/micro-F1 per epoch file: learning-curve figure only, the reported epoch stays the best-by-progress-signal one); the test split is untouched until the final report.
- Baseline: scripts/baseline_tfidf.py (TF-IDF + per-class logistic regression, thresholds tuned on val for classes with >= 5 val positives), results/baseline_val.csv.

## Classifier validation result
- Val only. Thresholds were tuned on the same val split they are scored on, so every number below is optimistic. The classifier has no held-out test score: decision 2026-12-18, val-only, no retrain. The CUAD test split was not read or scored.
- Val: 3425 clauses, 41 classes. Macro-F1 is reported over the 40 classes with >= 1 val positive (headline) and over the 33 tuned classes (>= 5 val positives); micro-F1 over all classes.
- `results/` is gitignored; the CSV and val_probs files below are local only, identified by sha256.

| model | run (epoch) | macro-F1 (>= 1 val pos, 40) | macro-F1 (tuned, 33) | micro-F1 | check |
|---|---|---|---|---|---|
| legal-bert-base-uncased | legalbert (epoch 5) | 0.607 | 0.697 | 0.680 | recomputed, byte-identical to CSV |
| deberta-v3-base | deberta2 (epoch 5) | 0.530 | 0.629 | 0.620 | recomputed, byte-identical to CSV |
| TF-IDF + logistic regression | baseline | 0.579 | 0.672 | 0.689 | CSV only, not recomputed (no probs file) |

"Recomputed" means `val_report` from `stages/classify/thresholds.py` was run on the val_probs file with the labels from data/processed/val.jsonl, and the rendered CSV matched the stored CSV byte for byte.

Differences, legal-bert minus each other model (from unrounded values):

| comparison | macro-F1 (>= 1 val pos) | macro-F1 (tuned) | micro-F1 |
|---|---|---|---|
| legal-bert − DeBERTa | +0.076 | +0.068 | +0.060 |
| legal-bert − TF-IDF | +0.028 | +0.025 | −0.008 |

- Decision margin of 0.03 macro-F1, set in the project handoff of 2026-12-18; not recorded in the repo before the validation results existed: legal-bert must beat each comparator by >= 0.03 macro-F1 (>= 1 val positive). Against DeBERTa it clears the margin (+0.076 macro-F1; 0.60670 − 0.53029); the micro-F1 difference is +0.060, also above 0.03, but the margin itself is defined on macro-F1 only. Against TF-IDF it does not (+0.028, below 0.03); the gain over TF-IDF is reported as small. TF-IDF has the higher micro-F1 (0.689 vs 0.680).
- Classes with fewer than 5 val positives (threshold fixed at 0.5, not tuned), val positives in brackets: Affiliate License-Licensor (1), Most Favored Nation (3), No-Solicit Of Customers (0), Non-Disparagement (4), Price Restrictions (4), Source Code Escrow (1), Third Party Beneficiary (2), Unlimited/All-You-Can-Eat-License (1).

Recorded config:

| run | model revision | lr | batch | grad_accum | max_len | epochs | seed |
|---|---|---|---|---|---|---|---|
| legalbert | nlpaueb/legal-bert-base-uncased `15b570cbf88259610b082a167dacc190124f60f6` | 2e-05 | 8 | 4 | 512 | 5 | 42 |
| deberta2 | microsoft/deberta-v3-base `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` | 2e-05 | 8 | 4 | 512 | 5 | 42 |

- deberta2 run.json also records fp16 true, max_pos_weight 50.0, warmup_ratio 0.1, best epoch 5 by the micro-F1@0.5 progress signal; its val_probs.npy has the same sha256 as val_probs_epoch5.npy.
- **legalbert run.json was reconstructed by hand** after a MANIFEST.txt crash: hyperparameters were copied from the launch command and the best epoch (5) was inferred from the logged progress line. It records no fp16, pos_weight or warmup values and no per-epoch history.
- legalbert8_partial never finished; epoch 6 reproduces its CSV; not reported.
- Data sha256 (both run.json files agree). These refer to the data/kaggle/* files the models were trained on: train.jsonl `9d63284f7437c786570e3e7e1be02d98826d98422ed56d9e6c83ed05858ea090`, val.jsonl `b5cbc865f43ed981779c5bb939c42b3504117ada18a8b70dda5be48fef800967`, categories.json `43b5b939c33064ed2ccfa80a731c07d6ca9b8c65c1a4a211bca626bd7d873ca4`. data/processed/val.jsonl (used for scoring) has the same 3425 rows with identical clause ids and labels in the same order, but a different file hash (`72c7c1f506aa07639e680f04e22a57c62b103a34b46246f03dcd3cda5215eaad`) because it stores a canonical span instead of clause text.
- Result files sha256 (gitignored, local only):
  - results/legalbert_val.csv `a859aac012c115e5001feb602a254fe73de436516fe4123ef01a2a83cee63975`
  - results/legalbert/val_probs.npy `1c3ece1f4b38c5bc10d7218efcd335deb525b6f5620eb1e401e456df64ecd0fc`
  - results/deberta2_val.csv `c5f02009d5ea25ec681ee13c0ee1d4cb02560e918e17064749eaf036b89d6fe9`
  - results/deberta2/val_probs.npy `5c1ec8c3a516f47f1193dc226b13df449ea5cc7e5a3df0b32fd698198f8794e1`
  - results/baseline_val.csv `3882e33eaa88dfb0c1109439773ee3a71552adb3b14aa7faaed5e1e3f038406f`

## Data flow
upload -> ingest (+OCR if no text layer) -> normalized text + char map -> segment -> classify
-> summarize | retrieve+map | advise -> decompose into atomic claims -> NLI verify
-> unsupported: regenerate (max 2) and re-verify -> result JSON -> API -> UI / export.
Evidence: summaries use the clause; mapping and advice use clause + requirement.

## Decisions that are expensive to reverse
1. Canonical normalized text and char offsets (OCR uses the same normalizer).
2. CUAD split by contract, frozen manifest in data/splits/.
3. Versioned result schema.
4. Ports for LLM, NLI, embedder, OCR.
5. One analyze_contract() for API and eval.
6. Gold claims split dev/test before threshold tuning; gold spans use *_span_raw (raw text offsets) until the normalizer exists.
7. Reg chunk schema: act, section, heading, date, in_force_from; retrieval gold labels are assigned per section and inherited by every chunk of that section (chunks exist only to bound length).

## Deferred
DPDP/GDPR corpus, cross-reference resolution, auth, Docker/hosting, CI server, OCR tuning.
Gemini pacing: `Pacer` in adapters/gemini_client.py enforces `gemini_min_interval_s` (default 5.0) between the starts of consecutive real calls; primary, retry and fallback share one clock, the first call never waits, and cache hits never reach it. Per process, not thread-safe; a second process or concurrent script is not paced against the first. Retries and fallbacks are charged to the BudgetGuard before they are made.

## NLI verifier (F8)
- Model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, revision pinned in configs/models.lock.yaml, snapshot in models/ (scripts/download_nli.py). `adapters/nli_hf.py` reads labels from id2label and raises EvidenceTooLongError for a pair over 512 wordpieces; nothing is truncated.
- Decision (max over evidence windows): e >= t_high supported; else k >= t_contra or e < t_low unsupported; else uncertain (= domain Label.ABSTAIN). When both e >= t_high and k >= t_contra hold, supported wins. Gold `skip` is never a prediction: it is dropped and counted before scoring.
- Windows: whole sentences packed to `window_words` (configs/verifier_window.json, from the p95 per-text wordpiece/word ratio over regs chunks + CUAD train clauses, `scripts/measure_nli_window.py`), one sentence of overlap unless overlap + next sentence exceeds the budget; a longer sentence is its own window. p95, not p99: p99 (4.33) is driven by dash-run clauses and split normal clauses; decided before any label was scored.
- Tuning (stages/verify/tuning.py, rule id in the thresholds file): maximise precision of "unsupported" subject to recall >= 0.90 on dev; grid {0.01, 0.02, 0.05..0.95 step 0.05, 0.98, 0.99} for all three thresholds, t_low <= t_high; ties: higher t_high, fewer abstains, higher t_low, higher t_contra. Abstain is not an "unsupported" call (a gold-unsupported abstain is a recall miss). Dev is about 60 clauses and about 300 claims.
- Gold per split: `scripts/export_split_claims.py --primary NAME` writes data/gold/claims_{dev,eval}.jsonl from the primary annotator only; other annotators count only for `scripts/cohen_kappa.py`. `--suite verify --claims PATH` refuses the dev file (content hash or any shared claim id).

## Verifier evaluation result (F8)
- Run: `python -m legallens.evaluation.run --suite verify --claims data/gold/claims_eval.jsonl`, executed once; thresholds were not changed afterwards. CI method committed before the eval run (f53dd81).
- Thresholds (frozen, `configs/verifier_thresholds.json`, `target_met` false): t_high 0.99, t_low 0.99, t_contra 0.99.
- sha256: claims_dev.jsonl `01648e6b104f5b9196a50be9fcf2cf82cb87b0cac1f03a0f36057c9c8b5248e8`; claims_eval.jsonl `c82240e2856ffb9ba2469f44c0587a7a75a8aa27c8cdf701eb167a6d08fd5a16`; verifier_thresholds.json `65b6475aac91ff4089cecb5685c0165bfa7feb2bf4ca844b99b98f47f687830b`; results/verify_eval.md `80db45c14d2c1a209dc8b9a4eabfe92083b1d3c1acdce973549a0ea13db3fa58`.
- `results/verify_eval.md` is local-only (gitignored); the eval numbers below are copied from it verbatim.

Eval (n=159, skip=0, abstain=0, abstain_rate=0.000). 95% percentile bootstrap CI, 1000 resamples, seed 42, resampled by clause (32 clauses):

| metric | point | 95% CI | undefined resamples |
|---|---|---|---|
| accuracy | 0.522 | [0.417, 0.627] | 0 |
| unsupported precision | 0.284 | [0.190, 0.392] | 0 |
| unsupported recall | 0.658 | [0.452, 0.846] | 0 |
| unsupported F1 | 0.397 | [0.276, 0.511] | 0 |

Confusion (rows gold, cols predicted):

| gold | supported | unsupported | abstain |
|---|---|---|---|
| supported | 58 | 63 | 0 |
| unsupported | 13 | 25 | 0 |

Dev (tuning set, 273 scored): unsupported precision 0.520, recall 0.512, accuracy 0.560, target_met false.

Result is weak: eval unsupported precision 0.284, recall 0.658; reported as measured; thresholds frozen, no re-tune.

## V2 verifier screening and exploratory eval
This is a negative result: no V2 candidate reached the pre-registered bar. Flan-T5-Large was then run on eval once as an exploratory result (deviation, `docs/v2_preregistration.md` addendum 2); it did not beat V1, and the verifier stays V1.

- Pre-registration: `docs/v2_preregistration.md` (commit b31398d) and its addendum (commit 4337981), both written before any V2 model scored a claim. Selection rule: highest dev AUC-PR for "unsupported", ties to the smaller model. Go/no-go bar: selected model needs dev AUC-ROC >= 0.70 (a judgment call, not derived).
- Data: `data/gold/claims_dev.jsonl` only, n=273 scored, base rate of "unsupported" 0.458. Eval and CUAD test were not read.
- V1 dev diagnostic (`scripts/diagnose_verifier_dev.py`, DeBERTa-v3-base-mnli-fever-anli): AUC-ROC 0.588 / AUC-PR 0.564 for score 1-e; 0.555 / 0.502 for score k.
- V2 candidates (`scripts/diagnose_verifier_v2_dev.py`, MiniCheck commit `b58b9fa69acbd1015ec970fa65dd752413a053d2`, unsupported score = 1 - P(supported), max over MiniCheck's native chunks):

| model | revision | AUC-ROC | AUC-PR | p@r0.3 | p@r0.5 | p@r0.7 | p@r0.9 |
|---|---|---|---|---|---|---|---|
| lytang/MiniCheck-Flan-T5-Large | `96eafd01cee2d16cf81aaa2fb226b14f422a37b3` | 0.685 | 0.664 | 0.870 | 0.624 | 0.545 | 0.521 |
| lytang/MiniCheck-DeBERTa-v3-Large | `2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb` | 0.633 | 0.623 | 0.679 | 0.589 | 0.537 | 0.470 |

- Selection: Flan-T5-Large (higher dev AUC-PR, 0.664 vs 0.623).
- Bar: Flan-T5-Large dev AUC-ROC 0.685 < 0.70. Bar not met; the pre-registration said no V2 eval run and no V2 ablation. Deviation (addendum 2, decided after the dev numbers and with V1's eval result known): one exploratory eval run, below.
- T5 weight-tying check: transformers printed a weight-tying warning when loading MiniCheck-Flan-T5-Large. Investigated read-only: config, checkpoint tensors and the transformers 5.18 tying logic indicate the checkpoint's own lm_head is used and no output scaling applies, matching the authors' setup; the 4.34 source was not read and in-memory weights were not compared, so this is indirect evidence only. No change to scores.

### V2 exploratory eval result
- Status: EXPLORATORY, not a pre-registered success (bar not met). Run once: `scripts/eval_v2_verifier.py`, offline, fp32, batch size 1. Outputs `results/verify_v2_eval.{md,csv,lock}` (gitignored, local-only); the numbers below are copied from `results/verify_v2_eval.md`.
- sha256: results/verify_v2_eval.md `4cfe3b3d58879c7fbcccf7c9b11d132e33a3c3981a566c1cc27fe4f293ba1a23`; results/verify_v2_eval.csv `448053c93eeb20bf21682f282f86f73e9ec385fd1fb1b887aa259a173abb654e`.
- Threshold: unsupported iff 1 - P(supported) >= 0.02133011817932129, chosen on dev to maximise unsupported F1 (`scripts/tune_v2_threshold.py`), written before eval was read to `configs/verifier_v2_thresholds.json` (sha256 `119c094c89f789ca54512af9778aa2771563be3ca1b1022c5d27dc2288d6f06e`). No abstain.
- Eval n=159, skip=0, abstain=0. Base rate of "unsupported" on eval: 38/159 = 0.239. 95% percentile bootstrap CI, 1000 resamples, seed 42, resampled by clause (32 clauses), same method as V1:

| metric | V2 point | V2 95% CI | V1 point | V1 95% CI |
|---|---|---|---|---|
| accuracy | 0.358 | [0.272, 0.444] | 0.522 | [0.417, 0.627] |
| unsupported precision | 0.238 | [0.154, 0.333] | 0.284 | [0.190, 0.392] |
| unsupported recall | 0.763 | [0.566, 0.956] | 0.658 | [0.452, 0.846] |
| unsupported F1 | 0.362 | [0.248, 0.474] | 0.397 | [0.276, 0.511] |

V2 confusion (rows gold, cols predicted):

| gold | supported | unsupported | abstain |
|---|---|---|---|
| supported | 28 | 93 | 0 |
| unsupported | 9 | 29 | 0 |

- V2 flags 93 of 121 gold-supported claims as unsupported (V1: 63 of 121).
- AUC-ROC of 1 - P(supported) on eval: 0.622 (supplementary, threshold-free, not pre-registered). V1 eval AUC-ROC is not available: V1 per-claim eval scores were not saved, and V1 was not re-scored.
- Conclusion: V2 is not better than V1.
- V2 unsupported precision equals the eval base rate (0.238 vs 0.239).
- V1's precision CI [0.190, 0.392] also contains the base rate 0.239, so neither verifier demonstrably beats flagging at random on precision.
- The regeneration ablation was not re-run for V2.

### V3 combiner (dev only, Addendum 3)
Pre-registered in `docs/v2_preregistration.md` addendum 3 (commit 2c40856) before any combined score was computed, and after the V1 and V2 eval results had been seen. Run once with `scripts/diagnose_v3_combiner_dev.py`, which reads only the two dev score CSVs and `claims_dev.jsonl` (for the clause key) and refuses eval by hash and by dev-id whitelist. Logistic regression (L2, C=1.0, standardised inside each fold, no hyperparameter search) on [1-e, k, 1-p_supported], 5-fold cross-validation grouped by clause, seed 42. Dev n=273 (125 unsupported, 148 supported, 60 clauses). Out-of-fold AUC-ROC 0.597, AUC-PR 0.609, precision at recall 0.5 = 0.562 and at recall 0.7 = 0.475. Single-feature dev AUC-ROC: 0.588 (1-e), 0.555 (k), 0.685 (1-p_supported). Bar (out-of-fold AUC-ROC >= 0.70) not met: no eval run, no final model fitted, no threshold chosen. The combination did not beat T5 alone (0.597 vs 0.685).

## Regeneration ablation result (F9)
- Run once, replay only, thresholds frozen, no re-run. `python -m legallens.evaluation.run --suite regen --replay --annotator yashwanth`; no LLM or network calls (local NLI only, offline).
- `results/` is gitignored; the table below is copied from `results/regen_eval.md`.
- sha256: results/regen_eval.md `e4075a717eaebe8dad701ca0d7d6b0e4d11a7726912455c636af4d79603108cc`; results/regen_eval.csv `c9481f9707e7f55d4746ee4258059869fb5f5d1e1ee000a3328c50f65d30816a`.
- Frozen inputs (sha256, last commit): claim_pool.jsonl `cc4c957d52efed48268c8f5048135ebc12b1f087c5eaecdee123f793118c9609` (82382c4); claims_labels_yashwanth.jsonl `287a7819ff1b17bbb6f4bfe284f2bfe2d667b1fa9eed1648c0458f713dc2eb0b` (47167e5); regen_pool.jsonl `defb715fe7747a20e9fa04f5b544ea40b5fea724d51b1068a96e312015b41633` (a2749b5); regen_pool_labels_yashwanth.jsonl `7053a3a45bc8f47d53c046a07aecff004aa7974f5a8422892873485d3940bcab` (6726e8c).

clauses=32 regenerated=27 partially_verified=23 retries_used=52

| view | arm | clauses | displayed | scored | unsupported | rate | ci_low | ci_high | removed | retained_vs_round0 | supported_lost | empty_clauses | diff_vs_no_verifier | diff_low | diff_high | dropped_resamples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all_clauses | no_verifier | 32 | 159 | 159 | 38 | 0.239 | 0.164 | 0.319 | 0 | 1.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| all_clauses | flag_only_all | 32 | 159 | 159 | 38 | 0.239 | 0.164 | 0.319 | 0 | 1.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| all_clauses | flag_only_supported_shown | 32 | 71 | 71 | 13 | 0.183 | 0.071 | 0.319 | 0 | 0.447 | 63 | 6 | -0.056 | -0.143 | 0.036 | 0 |
| all_clauses | flag_only_flagged | 32 | 88 | 88 | 25 | 0.284 | 0.173 | 0.384 | 0 | 0.553 | 58 | 5 | 0.045 | -0.028 | 0.120 | 0 |
| all_clauses | regenerate | 32 | 75 | 75 | 21 | 0.280 | 0.143 | 0.448 | 79 | 0.472 | 67 | 8 | 0.041 | -0.071 | 0.190 | 0 |
| regenerated_clauses_only | no_verifier | 27 | 140 | 140 | 33 | 0.236 | 0.158 | 0.317 | 0 | 1.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| regenerated_clauses_only | flag_only_all | 27 | 140 | 140 | 33 | 0.236 | 0.158 | 0.317 | 0 | 1.000 | 0 | 0 | 0.000 | 0.000 | 0.000 | 0 |
| regenerated_clauses_only | flag_only_supported_shown | 27 | 52 | 52 | 8 | 0.154 | 0.055 | 0.279 | 0 | 0.371 | 63 | 6 | -0.082 | -0.173 | 0.027 | 0 |
| regenerated_clauses_only | flag_only_flagged | 27 | 88 | 88 | 25 | 0.284 | 0.185 | 0.390 | 0 | 0.629 | 44 | 0 | 0.048 | -0.014 | 0.111 | 0 |
| regenerated_clauses_only | regenerate | 27 | 56 | 56 | 16 | 0.286 | 0.133 | 0.492 | 79 | 0.400 | 67 | 8 | 0.050 | -0.086 | 0.239 | 0 |

- Round 0 (no_verifier): 38 of 159 = 0.239 human-unsupported. Eval labels contain 0 skips (counted from the label files, not printed by the suite).
- As measured: regenerate rate 0.280 [0.143, 0.448] vs no_verifier 0.239 [0.164, 0.319], paired difference +0.041 [-0.071, 0.190]; regenerate shows 75 of 159 claims, removes 79 and leaves 8 clauses empty. All paired-difference 95% CIs include zero; no resamples were dropped.

## Retrieval evaluation (F12)
- Index text: `stages/retrieve/text.py: indexed_chunks(chunks, headings)` is the only place that builds "heading + text"; BM25, the dense index and the reranker passage all read its output (setting `retrieval_index_headings`, default true). Chunk ids never change. `scripts/build_regs_index.py --variant headings|text_only|both` writes `regs_index_dir/headings/` and `regs_index_dir/text_only/`; each manifest records the corpus hash, the indexed-text hash, the model revisions and the file hashes, and the eval refuses a stale one. The older root index in cache/regs/ is text-only, unused by the eval, and still read by retrieve_demo and diagnose_retrieval.
- Arms: bm25_only, dense_only, hybrid (RRF, no rerank), hybrid_rerank (all on heading indexes) and hybrid_rerank_text_only (ablation, text-only indexes). The headline is hybrid_rerank with headings even if it scores worse than the ablation. The eval-only `retrieval_eval_final_k` (10) never changes the pipeline's `retrieval_final_k` (5).
- Gold: `data/gold/retrieval_queries.jsonl`, one row per query, labels at section level (`relevant_sections: [{act, section}]`) plus `corpus_sha256` (sha256 of the bytes of data/regs/chunks.jsonl). `scripts/list_corpus_sections.py` lists act, section, heading and the corpus hash and never calls the retriever; `scripts/validate_gold_retrieval.py` checks schema, labels in the corpus, duplicate ids and queries, and the corpus hash.
- Scoring (fixed before any query existed): chunks collapse to distinct sections in rank order, a section ranking at its first chunk; Recall@k = gold sections among the first k distinct sections / number of gold sections (so with 2 gold sections Recall@1 is at most 0.5), averaged over queries; MRR = 1 / rank of the first gold section in the top-10 list, else 0. **Headline Recall@5 is computed on the pipeline's own final_k=5 chunks** (what the pipeline returns); Recall@5 over the eval-only top-10 list is reported as secondary (`R@5_top10_secondary`), as are R@1, R@3, R@10 and MRR.
- Statistics: 95% percentile bootstrap over queries, 1000 resamples, seed 42 (`random_seed`), n printed. The same resample indices are used for every arm and metric, and for the paired difference (headline arm minus each other arm) of headline Recall@5 and MRR, with its 95% CI. Output: results/retrieval_eval.csv and .md (kind = arm | paired_diff).
- Run: `python -m legallens.evaluation.run --suite retrieval --gold data/gold/retrieval_queries.jsonl`; it stops on a missing or invalid gold file, a stale corpus hash, or a stale index. The corpus has 35 chunks in 30 sections, so Recall@10 is near its ceiling and CIs are wide for small n.

## Retrieval evaluation result (F12)
- Run once, no re-run. `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m legallens.evaluation.run --suite retrieval --gold data/gold/retrieval_queries.jsonl`; local models only, no LLM or network calls. n=60 (smoke_only skipped: 0); bootstrap 1000 resamples, seed 42, 95% percentile CI, same resamples for every row.
- Headline arm: hybrid_rerank on heading-prefixed indexes, pre-registered before any number existed and independent of the scores. Headline metric: R@5_headline on the pipeline's own final_k=5 chunks.
- `results/` is gitignored; the tables below are copied from `results/retrieval_eval.md`.
- sha256: results/retrieval_eval.md `36ba9333636fcddd5b1fdb16a9a0a2a01b8edf3a13f9024ff63a3d6276a9c81b`; results/retrieval_eval.csv `82ee106ab6fb0a2856176a61d6d25a0ae99c5e68bff78dc230a5fd3623c22d36`.
- Frozen inputs: data/gold/retrieval_queries.jsonl `a2c51a2a6a5622f12cd3f5ca9209f7834ec503819abbcad5e11ff2f156ff299b` (pinned in 05c2f20); corpus data/regs/chunks.jsonl `7f6e5452d5ad4d234b6a62c88d7993a60cacf7aecdd87d8fbe114e4c36427795`.

### Arms (headline arm first)

| arm | metric | n | mean | 95% CI |
|---|---|---|---|---|
| hybrid_rerank | R@5_headline | 60 | 0.925 | [0.867, 0.975] |
| hybrid_rerank | R@5_top10_secondary | 60 | 0.925 | [0.867, 0.975] |
| hybrid_rerank | MRR | 60 | 0.954 | [0.901, 0.992] |
| hybrid_rerank | R@1 | 60 | 0.750 | [0.667, 0.825] |
| hybrid_rerank | R@3 | 60 | 0.883 | [0.817, 0.942] |
| hybrid_rerank | R@10 | 60 | 0.958 | [0.925, 0.992] |
| hybrid | R@5_headline | 60 | 0.917 | [0.850, 0.975] |
| hybrid | R@5_top10_secondary | 60 | 0.917 | [0.850, 0.975] |
| hybrid | MRR | 60 | 0.906 | [0.833, 0.964] |
| hybrid | R@1 | 60 | 0.692 | [0.600, 0.783] |
| hybrid | R@3 | 60 | 0.850 | [0.775, 0.917] |
| hybrid | R@10 | 60 | 0.933 | [0.867, 0.983] |
| dense_only | R@5_headline | 60 | 0.917 | [0.850, 0.967] |
| dense_only | R@5_top10_secondary | 60 | 0.917 | [0.850, 0.967] |
| dense_only | MRR | 60 | 0.915 | [0.846, 0.969] |
| dense_only | R@1 | 60 | 0.700 | [0.608, 0.783] |
| dense_only | R@3 | 60 | 0.875 | [0.800, 0.933] |
| dense_only | R@10 | 60 | 0.933 | [0.875, 0.983] |
| bm25_only | R@5_headline | 60 | 0.850 | [0.758, 0.925] |
| bm25_only | R@5_top10_secondary | 60 | 0.850 | [0.758, 0.925] |
| bm25_only | MRR | 60 | 0.844 | [0.756, 0.922] |
| bm25_only | R@1 | 60 | 0.625 | [0.517, 0.725] |
| bm25_only | R@3 | 60 | 0.817 | [0.733, 0.892] |
| bm25_only | R@10 | 60 | 0.900 | [0.817, 0.958] |
| hybrid_rerank_text_only | R@5_headline | 60 | 0.908 | [0.850, 0.958] |
| hybrid_rerank_text_only | R@5_top10_secondary | 60 | 0.908 | [0.850, 0.958] |
| hybrid_rerank_text_only | MRR | 60 | 0.907 | [0.843, 0.958] |
| hybrid_rerank_text_only | R@1 | 60 | 0.675 | [0.575, 0.758] |
| hybrid_rerank_text_only | R@3 | 60 | 0.825 | [0.742, 0.900] |
| hybrid_rerank_text_only | R@10 | 60 | 0.958 | [0.925, 0.992] |

### Paired difference, headline arm minus each other arm

| arm | vs | metric | n | diff | 95% CI |
|---|---|---|---|---|---|
| hybrid_rerank | hybrid | R@5_headline | 60 | +0.008 | [-0.067, 0.092] |
| hybrid_rerank | hybrid | MRR | 60 | +0.049 | [0.006, 0.104] |
| hybrid_rerank | dense_only | R@5_headline | 60 | +0.008 | [-0.067, 0.083] |
| hybrid_rerank | dense_only | MRR | 60 | +0.039 | [0.001, 0.083] |
| hybrid_rerank | bm25_only | R@5_headline | 60 | +0.075 | [-0.009, 0.175] |
| hybrid_rerank | bm25_only | MRR | 60 | +0.110 | [0.047, 0.185] |
| hybrid_rerank | hybrid_rerank_text_only | R@5_headline | 60 | +0.017 | [0.000, 0.042] |
| hybrid_rerank | hybrid_rerank_text_only | MRR | 60 | +0.048 | [-0.004, 0.105] |

- Chance baseline (descriptive context, not a pre-registered arm): expected R@5_headline of a uniformly random ranking of the 35 chunks, top 5 = 0.165 (0.1649). Formula: p(s) = 1 - C(35 - m_s, 5) / C(35, 5) is the chance that at least one of the m_s chunks of section s is in the top 5 (m_s = 1, 2, 3 gives 0.1429, 0.2689, 0.3797; 27 sections have 1 chunk, 1 has 2, 2 have 3); E[R@5_headline] = (1/60) * sum over queries q of (1/|G_q|) * sum over s in G_q of p(s), by linearity of expectation (38 queries have 1 gold section, 22 have 2). Computed analytically from data/regs/chunks.jsonl and the relevant_sections field only; no retriever, models or query text. No chance baseline was computed for MRR.
- As measured: hybrid_rerank has the highest point estimate on every metric except R@10, where it ties with hybrid_rerank_text_only at 0.958. On R@5_headline, three of four paired CIs include 0; the text_only CI is [0.000, 0.042]. MRR paired CIs exclude 0 vs bm25_only, hybrid and dense_only.
- Limitations: n=60; queries written by the system's author; the 4 burned smoke queries were not checked for overlap with the gold file; gold is section-level, not chunk- or span-level; small corpus (35 chunks, 30 sections).

## Regeneration loop and ablation (F9)
- stages/regenerate/loop.py: `run_clause(clause, round0, Fns(generate, decompose, verify), max_retries)`; domain imports only. Round 0 is the frozen pool, never regenerated. A retry runs only while the last valid round has an unsupported claim; abstain never triggers one (kept, flagged). Generator gets clause + previous summary + failing claims (configs/prompts/regenerate_v1.txt, sha256 stored on new rows); decomposer gets the summary only. An empty or claimless retry is spent. Shown = last valid round minus unsupported (round 0 minus unsupported if none valid); partially_verified when claims were dropped.
- pipeline/regenerate.py wires it to the pool's Steps (same local model, same decomposer, CachedLLM, separate guards). Max live calls for a full run: 32 eval clauses x 2 retries x 2 = 128 (64 local, 64 Gemini); replay and tests: 0.
- scripts/run_regeneration.py: `--dry-run`, `--live`, `--freeze` (writes data/gold/regen_pool.jsonl + .sha256 with only the displayed new claims that lack a label). Label them with `label_claims.py --pool regen_pool --annotator NAME` (labels in regen_pool_labels_NAME.jsonl). A claim whose clause sha256 and normalized text equal a labeled claim reuses that label.
- `python -m legallens.evaluation.run --suite regen --replay --annotator NAME`: needs configs/verifier_thresholds.json, human labels on the 159 eval round 0 claims and on the new claims; fails loudly otherwise. Arms: no_verifier, flag_only (all / shown-as-supported / flagged), regenerate. Rate = human-unsupported / displayed non-skip claims, 95% bootstrap by clause (seed 42, 1000), paired diff vs no_verifier, reported with removed, retained vs round 0, supported lost, empty clauses. Output: results/regen_eval.{csv,md}.

## Known data limitations
- **Mid-sentence clauses.** 18 of 92 distinct pool clauses (85 of 433 claim rows) start mid-sentence; 11 clauses (62 claim rows) start with "(", CUAD list items without their lead-in sentence. Counted by a first-character heuristic (first non-space character is not an uppercase letter or digit), so the numbers are approximate and also catch a few quote, bracket and dash openers. The pool is frozen and unchanged; this is reported as a limitation, not a defect to repair.
- **Copy-check failures.** 16 of 433 claims carry `copy_check: "fail"` (the summary states a number or duration the clause does not; `check_copy` in stages/summarize/summary.py); flagged, not dropped, all 433 were labeled (claim pool sha256 `cc4c957d52efed48268c8f5048135ebc12b1f087c5eaecdee123f793118c9609`).
- **claims_labels_yashwanth.jsonl provenance.** Per Yashwanth's statement on 2026-12-18, all 433 rows (432 non-skip, 1 skip) in claims_labels_yashwanth.jsonl were written by him. Earlier provenance records (data/gold/eval_provenance_claude_code.json and the earlier PROVENANCE line) said Claude Code wrote the 159 eval rows and dev rows 58-274; they are superseded by this statement and kept for history. Gold is exported with `scripts/export_split_claims.py --primary yashwanth` (reads `claims_labels_yashwanth.jsonl`, no annotator merging). `scripts/tune_verifier.py` has no `--primary`; it reads the exported `claims_dev.jsonl`.
- **Kappa.** The audit file `data/gold/eval_kappa_human_audit_22.jsonl` (annotator `yashwanth_blind_audit`, 22 rows) is Yashwanth's own blind re-label, so agreement with the main file is intra-annotator (self-consistency), not inter-annotator. No figure is cited until it is computed with the repo's kappa utility.
