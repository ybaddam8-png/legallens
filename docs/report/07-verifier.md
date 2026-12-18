# 7. Claim verification

<!-- Sources: ARCH § NLI verifier (F8), § Verifier evaluation result (F8), § V2 verifier screening and exploratory eval, § Known data limitations; docs/v2_preregistration.md (both addenda); results/verify_eval.md and results/verify_v2_eval.md (local, sha256 recorded in ARCH). ARCH = ARCHITECTURE.md. -->

The verifier checks each atomic claim against the clause it was generated from and labels it supported, unsupported or abstain. This chapter reports the first verifier (V1), how its thresholds were tuned, its evaluation result, a dev diagnostic, the screening of a second verifier (V2) and one exploratory evaluation of V2. Both verifiers are weak. Neither demonstrably beats flagging claims at random on precision for "unsupported".

## 7.1 V1 design

- **Model.** MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli, at the revision pinned in configs/models.lock.yaml. Labels are read from the model's `id2label`. A pair longer than the model's input limit raises an error; nothing is truncated. <!-- src: ARCH § NLI verifier (F8) -->
- **Evidence windows.** The clause is split into whole sentences, which are packed into windows of at most `window_words` words with one sentence of overlap. A sentence longer than the window is its own window. The window size comes from the p95 wordpiece-to-word ratio; p99 (4.33) was rejected because dash-run clauses drive it and it would split normal clauses. The choice was made before any label was scored. The window figures are given in Chapter 9.3. <!-- src: ARCH § NLI verifier (F8) -->
- **Decision.** For each claim the verifier takes the maximum entailment probability e and the maximum contradiction probability k over the windows. If e ≥ t_high the claim is supported. Otherwise, if k ≥ t_contra or e < t_low, it is unsupported. Otherwise it is abstain. If both e ≥ t_high and k ≥ t_contra hold, supported wins. <!-- src: ARCH § NLI verifier (F8) -->
- **Scoring conventions.** Gold `skip` labels are dropped and counted before scoring; skip is never a prediction. Abstain is never an "unsupported" call, so a gold-unsupported claim that gets abstain counts as a recall miss, and abstain counts as wrong for accuracy. <!-- src: ARCH § NLI verifier (F8); results/verify_eval.md -->

## 7.2 Pre-registered tuning rule and the corner

- **Rule.** Fixed before tuning: maximise precision of "unsupported" on dev, subject to recall ≥ 0.90. All three thresholds were searched on the grid {0.01, 0.02, 0.05 to 0.95 in steps of 0.05, 0.98, 0.99}, with t_low ≤ t_high. Ties were broken by higher t_high, then fewer abstains, then higher t_low, then higher t_contra. <!-- src: ARCH § NLI verifier (F8) -->
- **Result.** No grid point reached the recall target. The search ended at the corner of the grid: t_high = t_low = t_contra = 0.99, and the thresholds file records `target_met: false`. On dev (273 scored claims) the frozen thresholds give unsupported precision 0.520, recall 0.512 and accuracy 0.560. <!-- src: ARCH § Verifier evaluation result (F8) -->
- At t_low = 0.99, any claim whose maximum entailment is below 0.99 is called unsupported. The thresholds were frozen as found and were not re-tuned. <!-- src: ARCH § Verifier evaluation result (F8); ARCH § NLI verifier (F8) -->

## 7.3 V1 evaluation result

The evaluation ran once on the 159 eval claims (32 clauses), with the thresholds frozen. The bootstrap method was committed before the run (f53dd81). <!-- src: ARCH § Verifier evaluation result (F8) -->

| metric | point | 95% CI |
|---|---|---|
| accuracy | 0.522 | [0.417, 0.627] |
| unsupported precision | 0.284 | [0.190, 0.392] |
| unsupported recall | 0.658 | [0.452, 0.846] |
| unsupported F1 | 0.397 | [0.276, 0.511] |

Table 7.1: V1 on eval, n = 159, skip = 0, abstain = 0. 95% percentile bootstrap, 1,000 resamples, seed 42, resampled by clause (32 clauses). <!-- src: ARCH § Verifier evaluation result (F8) -->

| gold \ predicted | supported | unsupported | abstain |
|---|---|---|---|
| supported | 58 | 63 | 0 |
| unsupported | 13 | 25 | 0 |

Table 7.2: V1 confusion matrix on eval. <!-- src: ARCH § Verifier evaluation result (F8) -->

The result is weak. V1 flags 63 of the 121 supported claims as unsupported, and fewer than one in three of its "unsupported" calls is correct (precision 0.284). <!-- src: ARCH § Verifier evaluation result (F8); ARCH § V2 verifier screening and exploratory eval (63 of 121) -->

## 7.4 Dev diagnostic

After tuning, a descriptive diagnostic scored the dev claims with V1 and measured how well its raw scores separate the classes, independent of any threshold. It changed no threshold and did not read the eval file. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

- Score 1 − e: AUC-ROC 0.588, AUC-PR 0.564.
- Score k: AUC-ROC 0.555, AUC-PR 0.502.
- The dev base rate of "unsupported" is 0.458, which is what AUC-PR would be for a random score.

<!-- src: ARCH § V2 verifier screening and exploratory eval -->

An AUC-ROC of 0.588 means V1's scores separate supported from unsupported claims only slightly better than chance on dev. This is consistent with the threshold search ending at its corner, but the diagnostic does not explain why.

## 7.5 V2 screening (dev only)

- **Disclosure.** V2 was decided after V1's eval result had been seen. It is a second look at the same eval set and is reported as such. <!-- src: docs/v2_preregistration.md; ARCH § V2 verifier screening and exploratory eval -->
- **Pre-registration.** Written before any V2 model scored a claim (commits b31398d and 4337981). Candidates, at most two: MiniCheck-Flan-T5-Large and MiniCheck-DeBERTa-v3-Large. Selection rule: highest dev AUC-PR for "unsupported", ties to the smaller model. Go/no-go bar: the selected model needs dev AUC-ROC ≥ 0.70. The bar was a judgement call set in advance, not derived from data. <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- **Scoring.** The unsupported score is 1 − P(supported), taken as the maximum over MiniCheck's native chunks of the whole clause (MiniCheck commit `b58b9fa`). Data: dev claims only, n = 273 scored. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

| model | AUC-ROC | AUC-PR | p@r0.3 | p@r0.5 | p@r0.7 | p@r0.9 |
|---|---|---|---|---|---|---|
| MiniCheck-Flan-T5-Large | 0.685 | 0.664 | 0.870 | 0.624 | 0.545 | 0.521 |
| MiniCheck-DeBERTa-v3-Large | 0.633 | 0.623 | 0.679 | 0.589 | 0.537 | 0.470 |

Table 7.3: V2 candidates on dev, n = 273. p@rX is the precision for "unsupported" at recall ≥ X. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

- **Selection.** Flan-T5-Large had the higher dev AUC-PR (0.664 against 0.623). <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- **Bar.** Its dev AUC-ROC was 0.685, below the 0.70 bar. Under the pre-registration, V2 would therefore not be run on eval and the report would present V1 plus this negative result. <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- **Weight-tying caveat.** transformers printed a weight-tying warning when loading MiniCheck-Flan-T5-Large. A read-only investigation (config, checkpoint tensors and the transformers 5.18 tying logic) indicates that the checkpoint's own output layer is used and no output scaling applies, as in the authors' setup. The 4.34 source was not read and the in-memory weights were not compared, so this is indirect evidence only. No score was changed. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

## 7.5b Combiner attempt (V3)

- **Timing.** Pre-registered (addendum 3) before any combined score was computed, but after the V1 and V2 eval results had been seen. Dev only; the eval claims were not read. <!-- src: docs/v2_preregistration.md addendum 3; ARCH § V3 combiner (dev only, Addendum 3) -->
- **Method.** Logistic regression (L2, C = 1.0, standardised inside each fold, no hyperparameter search) on the three dev scores 1 − e, k and 1 − P(supported), with 5-fold cross-validation grouped by clause, seed 42. Dev n = 273 (125 unsupported, 60 clauses). <!-- src: ARCH § V3 combiner (dev only, Addendum 3) -->
- **Result.** Out-of-fold AUC-ROC 0.597 and AUC-PR 0.609; precision for "unsupported" 0.562 at recall 0.5 and 0.475 at recall 0.7. Single-feature dev AUC-ROC: 0.588 (1 − e), 0.555 (k), 0.685 (1 − P(supported)). <!-- src: ARCH § V3 combiner (dev only, Addendum 3) -->
- **Bar.** The out-of-fold AUC-ROC is below the 0.70 bar, so there was no eval run, no final model and no threshold. The combination did not beat T5 alone. <!-- src: ARCH § V3 combiner (dev only, Addendum 3) -->

## 7.6 Exploratory V2 evaluation (deviation)

- **Deviation.** After the dev numbers were seen, and with V1's eval result known, the pre-registration was amended (addendum 2): Flan-T5-Large would be run on eval once, as an exploratory result and not as a pre-registered success. DeBERTa-v3-Large was not run on eval. <!-- src: docs/v2_preregistration.md addendum 2; ARCH § V2 verifier screening and exploratory eval -->
- **Threshold.** One threshold on 1 − P(supported), chosen on dev to maximise F1 for "unsupported", with no abstain: 0.02133011817932129. It was written to its own config file before the eval file was read, and that file's sha256 is recorded. <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- The run happened once, offline. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

| metric | V2 point | V2 95% CI | V1 point | V1 95% CI |
|---|---|---|---|---|
| accuracy | 0.358 | [0.272, 0.444] | 0.522 | [0.417, 0.627] |
| unsupported precision | 0.238 | [0.154, 0.333] | 0.284 | [0.190, 0.392] |
| unsupported recall | 0.763 | [0.566, 0.956] | 0.658 | [0.452, 0.846] |
| unsupported F1 | 0.362 | [0.248, 0.474] | 0.397 | [0.276, 0.511] |

Table 7.4: V2 (exploratory) and V1 on eval, n = 159. Same bootstrap as Table 7.1 (1,000 resamples, seed 42, by clause, 32 clauses). <!-- src: ARCH § V2 verifier screening and exploratory eval -->

| gold \ predicted | supported | unsupported |
|---|---|---|
| supported | 28 | 93 |
| unsupported | 9 | 29 |

Table 7.5: V2 confusion matrix on eval (no abstain). <!-- src: ARCH § V2 verifier screening and exploratory eval -->

- V2 flags 93 of the 121 supported claims as unsupported (V1: 63 of 121). <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- The eval base rate of "unsupported" is 38 of 159 = 0.239. Flagging claims at random would give an expected precision equal to that rate. <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- AUC-ROC of 1 − P(supported) on eval is 0.622. This is supplementary and threshold-free, and was not pre-registered. V1's eval AUC-ROC is not available, because V1's per-claim eval scores were not saved and V1 was not re-scored. <!-- src: ARCH § V2 verifier screening and exploratory eval -->

**As measured:**

- V2 is not better than V1.
- V2's precision for "unsupported" (0.238) equals the eval base rate (0.239).
- V1's precision interval [0.190, 0.392] also contains the base rate, so neither verifier demonstrably beats flagging at random on precision.
- The regeneration ablation (Chapter 8) used V1 and was not re-run for V2.

<!-- src: ARCH § V2 verifier screening and exploratory eval -->

## 7.7 Possible reasons (hypotheses, not tested)

None of these was tested. They are listed so that later work can test them, not as explanations.

- **Domain shift.** V1 was trained on MNLI, FEVER and ANLI, which are general-domain text. Contract clauses use long sentences, cross-references and defined terms. <!-- src: model name, ARCH § NLI verifier (F8) -->
- **Clipped clause spans.** 18 of 92 pool clauses start mid-sentence, so some evidence lacks its lead-in. <!-- src: ARCH § Known data limitations -->
- **How claims were made.** The claims were decomposed by Gemini from summaries written by qwen2.5:3b (Chapter 4). Claims that paraphrase or abstract from the clause may be hard for an NLI model to match to the clause text, even when a human reads them as supported. <!-- src: Chapter 4.3 -->
- **Labels.** All gold labels come from one annotator, with no agreement figure (Chapter 9.4). <!-- src: ARCH § Known data limitations -->
- **Small tuning set.** Thresholds were tuned on 273 dev claims. <!-- src: ARCH § V2 verifier screening and exploratory eval -->
