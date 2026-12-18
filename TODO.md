# TODO

## Now
- [ ] Review the 10 seed claim_text labels (data/gold/seed/claims.jsonl) before committing
- [ ] Put GEMINI_API_KEY in .env (never in chat)
- [x] Domain models, ports, config, logging, LLM cache + budget guard, tests
- [x] Gold-set schemas (4 sets) + 10 seed claims (smoke-only); smoke eval in replay mode
- [ ] Install Ollama in WSL; check a 3B-class model fits the 6 GB GPU
- [x] Download CUAD (HF parquet revision d9c4ee0, in data/cuad/hf)
- [x] Write the contract-level CUAD split manifest (data/splits/cuad_split.json, uncommitted: review, then commit)

## Next
- [ ] Install skills engineering-standards + genai-project, re-run the doc audit (week-1 audit was against general best practice)
- [x] LLM backend adapters (gemini_client, ollama_client) behind LLMClient
- [ ] Live eval mode
- [x] Claim-pool tooling built (stages summarize/claims, scripts make_claims_pool_manifest, generate_claim_pool, label_claims, gold_status; docs/labeling_guidelines.md). Not yet run: manifest, pilot, full run, freeze, labeling
- [ ] Claim pool: gold target is 200 claims (cut from 240 on 2026-12-10). Pre-registered 2026-12-16, before any label exists. Reserve clauses are unlocked strictly in rank order, never chosen by content: (a) if after labeling all dev claims from dev ranks 1-60 there are fewer than 40 unsupported: unlock dev ranks 61-80 and label them; (b) if still fewer than 40: build the targeted-mutation set in its own file (source="mutation"), reported separately; (c) if total non-skip labeled claims (dev + eval) are fewer than 200: unlock eval ranks 33-45
- [ ] Old 240 figure still printed in the `note` of data/splits/cuad_split.json and in NOTE of scripts/make_cuad_split.py (a regeneration test compares them, so change both together; the split file hash changes, ids do not)
- [ ] Eval report must count cached responses where response.model != request.model, so fallback mixing is visible in the ablation
- [ ] Known gap: adapter-forced temperature, seed and num_ctx are not in the LLM cache key (request.params), so changing random_seed or ollama_num_ctx does not invalidate cached answers
- [x] configs/models.lock.yaml with the first model download (legal-bert tokenizer, bge, NLI)
- [ ] Gate gaps: ruff format check, mypy on tests, coverage floor, token/RPM ceilings
- [ ] Gold freeze: record sha256 of gold files once thresholds are tuned
- [x] Regs corpus: IT Act ss. 10A, 43A, 72A and SPDI Rules 3-8 added (extractor layout flags, tests); CORPUS FREEZE sha256 in SESSION-LOG.md
- [ ] Read the s.44(2) commencement date from G.S.R. 843(E) / the India Code DPDP Act PDF; decide whether the report needs an in_force_until field or only a limitation sentence
- [ ] Gold labels against the regs corpus must be stamped with the new chunks.jsonl hash, not the superseded ICA-only one
- [x] Canonical normalizer + F2 segmenter (stages/ingest/normalize.py, stages/segment/segment.py)
- [x] CUAD prep + TF-IDF baseline (val macro-F1 0.579 over 40 classes with a val positive, micro 0.689; thresholds tuned and scored on the same val, so optimistic)
- [x] Week 2 CUAD prep (done: 5.81% > 384, max_len=512): tokenizer-count clauses with legal-bert wordpieces; if more than 5% exceed 384, lower the segment limit (whitespace tokens undercount wordpieces)
- [ ] Map gold `*_span_raw` (seed claims) to canonical offsets through the normalizer
- [ ] Ingest adapters for PDF, DOCX, TXT must call normalize_text; OCR output too
- [ ] Segmenter sanity on val-split contracts only (clause counts, min/max tokens) before any threshold choice
- [ ] Kaggle fine-tune notebook: legal-bert, then deberta-v3

- [ ] Known data limitations (mid-sentence pool clauses, record-only yashwanth labels, kappa meaning) are written up in ARCHITECTURE.md; add new data caveats there
- [ ] Known limitation: page legends repeat inside some contracts (about 1.8% of clauses on a 58-contract train sample, a lower bound). normalize_text does not strip them yet; cite in error analysis
- [x] Longest train clauses by wordpieces: inflated by runs of one character (hyphen rules, 84-114 dashes: 70-84% of chars), one wordpiece per dash
- [ ] Decide a collapse rule in normalize_text for long single-character runs (e.g. 4+ of - _ = . * to 3); 664 of 35,520 train clauses (1.9%) hold a run of 20+. Offset map already handles shrinking
- [ ] Run train_classifier.py on Kaggle (legal-bert first, then deberta-v3 with --no-fp16 if unstable), upload data/kaggle/ as a private dataset, then scripts/eval_val_probs.py on val_probs.npy (add --all-epochs for the learning-curve table; per-epoch files are val_probs_epoch{n}.npy). The fp16/GPU path was not exercised locally (CPU smoke on a tiny model only)
- [ ] Transformer fine-tune prep: reuse downsample_zero with settings.random_seed, max_len=512
- [ ] 8 of 41 classes have < 5 val positives (No-Solicit Of Customers has 0): report them as untuned, consider a contract-level CV for rare classes

- [ ] Verifier: after labeling, run scripts/export_split_claims.py --primary NAME, then scripts/tune_verifier.py (writes configs/verifier_thresholds.json once), then `python -m legallens.evaluation.run --suite verify --claims data/gold/claims_eval.jsonl`. Window uses the p95 ratio (p99 was driven by dash-run outliers; changed before any label was scored)
- [ ] Regeneration loop (not built)

- [ ] Retrieval eval: write data/gold/retrieval_queries.jsonl by hand (list sections with scripts/list_corpus_sections.py, copy its corpus_sha256 into each row), run scripts/validate_gold_retrieval.py, then `python -m legallens.evaluation.run --suite retrieval --gold data/gold/retrieval_queries.jsonl`. Eval not yet run on any query. Indexes for both variants built locally (cache/regs/headings, cache/regs/text_only); rebuild if chunks.jsonl or the heading rule changes

- [ ] PROVENANCE + RUBRIC (2026-12-16, updated 2026-12-18): dev labels in data/gold/claims_labels_yashwanth.jsonl were unified under one strict-entailment rubric. Per Yashwanth's statement on 2026-12-18, all 433 rows (432 non-skip, 1 skip) in claims_labels_yashwanth.jsonl were written by him. Earlier provenance records (data/gold/eval_provenance_claude_code.json and the earlier PROVENANCE line) said Claude Code wrote the 159 eval rows and dev rows 58-274; they are superseded by this statement and kept for history. Superseded history: first 57 rows (labeled_at <= 13:34:45 UTC) hand-labeled, 9 relabeled (8 s->u, 1 u->s), rows 58-274 (217) recorded as Claude-written, 7 later flipped. File has no per-row provenance field: use labeled_at. Audit trail: backups/adjudication_changelog.md (gitignored); pre-edit snapshot backups/dev_pre_cleanup_274.jsonl. Subsets (ids+labels, backups/): dev_gold_57_ids.jsonl = 57 rows (30 s / 27 u); dev_clean_273_ids.jsonl = 273 non-skip rows (148 s / 125 u); full 274 = 148 s / 125 u / 1 skip. Superseded 2026-12-18: the plan to tune on dev_clean_273, then re-tune on dev_gold_57 (its premise was AI-decided dev rows). Tune on the full dev export: export_split_claims.py --primary yashwanth, then tune_verifier.py --dev on the exported claims_dev.jsonl. Check gold_status dev counts first. No kappa figure is cited until computed with the repo's kappa utility.

- [ ] F9 ablation not run. Blockers: tune thresholds (configs/verifier_thresholds.json), human labels for the 159 eval round 0 claims, then run_regeneration.py --live, --freeze, label regen_pool, then --suite regen --replay
- [ ] regen_pool freeze is append-only: if thresholds change after a freeze the old rows must still be produced, else --freeze stops

## Later
- [ ] Regulatory corpus chunks, hybrid retrieval, verifier, advise, OCR, UI
