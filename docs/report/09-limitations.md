# 9. Limitations and negative results

<!-- Sources are named per item. -->

## 9.1 Cut components

These components were designed and not built. Nothing in the repository fakes or stubs them. <!-- src: Chapter 3.5; ARCH § Priorities, § Folder structure, § Key files; AGENTS.md § Quality -->

| component | consequence |
|---|---|
| End-to-end pipeline (`analyze_contract`, pipeline/run.py) | No contract can be processed from upload to result; each component is evaluated on its own. |
| PDF / DOCX ingest | Inputs are CUAD text and the statute files only. |
| OCR | Scanned documents are not handled. |
| Legal guidance (advise) | No guidance output, so the disclaimer requirement is untested. |
| Conflict mapping | Cut on 2026-12-18: at an eval precision of 0.284 for "unsupported", most conflict flags would be false. |
| API | No service interface. |
| UI | No user interface. |

Live evaluation mode was also not built. All evaluations run from cache (replay) or with local models only. <!-- src: AGENTS.md § LLM and model rules -->

## 9.2 Negative and weak results

1. **The verifier missed its target, and its thresholds are frozen.** Tuning targeted recall ≥ 0.90 for "unsupported" on dev; the thresholds file records `target_met: false` (t_high = t_low = t_contra = 0.99; dev precision 0.520, recall 0.512). On eval, precision for "unsupported" is 0.284 [0.190, 0.392] and recall 0.658 [0.452, 0.846]. V1 flags 63 of 121 supported claims. Thresholds were not changed after the eval run (Chapter 7). <!-- src: configs/verifier_thresholds.json; ARCH § Verifier evaluation result (F8); ARCH § V2 verifier screening and exploratory eval (63 of 121) -->
2. **Regeneration is a null result.** The regenerate arm's unsupported rate is 0.280 [0.143, 0.448], against 0.239 [0.164, 0.319] without verification; the paired difference is +0.041 [−0.071, 0.190]. Every paired-difference interval in the ablation includes zero. Regeneration also removes 79 claims and leaves 8 clauses empty. It was not re-run with V2 (Chapter 8). <!-- src: ARCH § Regeneration ablation result (F9); ARCH § V2 verifier screening and exploratory eval -->
3. **The classifier has only optimistic validation numbers.** Thresholds were tuned on val and scored on val, and there is no held-out test score (decision of 2026-12-18: val-only, no retrain). The gain over TF-IDF (+0.028 macro-F1) falls short of the 0.03 decision margin, and TF-IDF has the higher micro-F1. <!-- src: ARCH § Classifier validation result -->
4. **The 0.03 margin is a decision margin, not a pre-registration.** It was set in the 2026-12-18 handoff and was not recorded in the repository before the validation results existed. <!-- src: ARCH § Classifier validation result -->
5. **The second verifier missed its bar, and its eval run is exploratory.** MiniCheck-Flan-T5-Large reached dev AUC-ROC 0.685 against a pre-registered bar of 0.70. It was then run on eval once, a deviation decided after the dev numbers were seen. V2 itself was decided after V1's eval result had been seen, so V2 is a second look at the same eval set. On eval, V2's precision for "unsupported" is 0.238 [0.154, 0.333] and it flags 93 of 121 supported claims; it is not better than V1. <!-- src: ARCH § V2 verifier screening and exploratory eval; docs/v2_preregistration.md addendum 2 -->
6. **Neither verifier demonstrably beats random flagging on precision.** The eval base rate of "unsupported" is 0.239 (38 of 159). V2's precision equals it, and V1's precision interval [0.190, 0.392] contains it. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

## 9.3 Evaluation design limits

- **Retrieval gold** is section-level, has n = 60, and was written by the system's author. The 4 smoke queries were not checked for overlap with it. The corpus has 35 chunks in 30 sections. Results should be read against the 0.165 chance baseline, which is descriptive and was not pre-registered. <!-- src: ARCH § Retrieval evaluation result (F12) -->
- **The retrieval headline was fixed in advance**: arm and metric were written down on 2026-12-16, before the gold queries existed (Chapter 6.2). This protects against choosing a favourable arm afterwards, but not against the other limits listed here.
- **Window size.** The NLI evidence window is 214 words, derived from the p95 wordpiece-to-word ratio (1.923). p99 (4.33) was rejected because dash-run clauses drive it and it would split normal clauses. The choice was made on 2026-12-16, before any label was scored. Sentences longer than the window become their own window; 212 sentences exceed it. <!-- src: configs/verifier_window.json; ARCH § NLI verifier (F8) -->
- **Small claim sets.** The eval set has 159 claims in 32 clauses, and the bootstrap resamples by clause, so the intervals are wide. <!-- src: ARCH § Verifier evaluation result (F8) -->

## 9.4 Data and labelling

- **Provenance.** All 433 gold labels are the author's, as stated in Chapter 4.4. The git history holds an earlier, superseded record saying that an AI assistant wrote part of them (commit 47167e5 message; data/gold/eval_provenance_claude_code.json). <!-- src: author statement 2026-12-18; ARCH § Known data limitations -->
- **Single annotator.** There is no inter-annotator agreement figure. The 22-row blind re-label is by the same person and no kappa has been computed. <!-- src: ARCH § Known data limitations -->
- **How claims were made.** Claims were decomposed by Gemini from summaries written by qwen2.5:3b (Chapter 4.3), so the claim set reflects those two models. <!-- src: Chapter 4.3 (summarizer_model / decomposer_model fields of data/gold/claim_pool.jsonl) -->
- **Copy-check failures.** 16 of 433 claims carry `copy_check: "fail"` (the summary states a number or duration absent from the clause). They were flagged, not dropped. <!-- src: ARCH § Known data limitations -->
- **Mid-sentence clauses.** 18 of 92 pool clauses (85 of 433 claims) start mid-sentence; the count is approximate. <!-- src: ARCH § Known data limitations -->
- **Normaliser gaps.** Repeated page legends (about 1.8% of clauses, a lower bound) and long single-character runs (664 of 35,520 train clauses with a run of 20+) are not cleaned. <!-- src: TODO.md; SESSION-LOG 2026-10-05 -->
- **Regulatory text** was not verified against the Gazette, and the DPDP Act is not covered. <!-- src: SESSION-LOG 2026-12-15; ARCH § Deferred -->

## 9.5 Engineering gaps

- Adapter-forced temperature, seed and num_ctx are not part of the LLM cache key, so changing `random_seed` or `ollama_num_ctx` does not invalidate cached answers. <!-- src: TODO.md -->
- The budget ceilings count calls only; there are no token or requests-per-minute ceilings. <!-- src: AGENTS.md § LLM and model rules -->
- legal-bert's run.json was reconstructed by hand after a crash. <!-- src: ARCH § Classifier validation result -->
