# 5. Clause classification

<!-- Sources: ARCH § Classifier data (CUAD), § Classifier validation result; SESSION-LOG.md 2026-10-05 (CUAD prep, Kaggle kit), 2026-10-11, 2026-10-31. All numbers are validation numbers. -->

## 5.1 Task and setup

The task is multi-label: each clause gets any subset of the 41 CUAD categories (Chapter 4.1). Three models were compared:

- **TF-IDF + per-class logistic regression** (scripts/baseline_tfidf.py).
- **legal-bert-base-uncased**, fine-tuned on Kaggle.
- **deberta-v3-base**, fine-tuned on Kaggle as a comparator.

Fine-tuning used binary cross-entropy with pos_weight clipped at 50. The best epoch was chosen by val micro-F1 at a 0.5 threshold, used as a progress signal only. <!-- src: SESSION-LOG 2026-10-05 Kaggle kit -->

The training script writes only validation probabilities and run.json; trained weights are not kept. Thresholds and metrics are computed locally from the probabilities by scripts/eval_val_probs.py. <!-- src: ARCH § Classifier data (CUAD) -->

Sequence length: with the legal-bert tokenizer, train clauses have p50 77, p90 294, p99 469 and a maximum of 5,075 wordpieces. 5.81% exceed 384 and 0.43% exceed 512, so training uses max_len 512. <!-- src: SESSION-LOG 2026-10-05 CUAD prep; ARCH § Classifier data (CUAD) -->

| run | model revision | lr | batch | grad_accum | max_len | epochs | seed |
|---|---|---|---|---|---|---|---|
| legalbert | nlpaueb/legal-bert-base-uncased `15b570cbf88259610b082a167dacc190124f60f6` | 2e-05 | 8 | 4 | 512 | 5 | 42 |
| deberta2 | microsoft/deberta-v3-base `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` | 2e-05 | 8 | 4 | 512 | 5 | 42 |

Table 5.1: Recorded training configuration. <!-- src: ARCH § Classifier validation result -->

- deberta2's run.json also records fp16 true, max_pos_weight 50.0, warmup_ratio 0.1, and best epoch 5.
- **legalbert's run.json was reconstructed by hand** after a crash. The hyperparameters were copied from the launch command and the best epoch (5) was inferred from the logged progress line. It records no fp16, pos_weight or warmup values and no per-epoch history.
- A third run (legalbert8_partial) never finished and is not reported.

<!-- src: ARCH § Classifier validation result -->

## 5.2 Thresholds and metrics

Per-class thresholds are tuned on val for classes with at least 5 val positives. The other classes keep a fixed threshold of 0.5. Macro-F1 is reported over the 40 classes with at least one val positive (headline) and over the 33 tuned classes. Micro-F1 is computed over all classes. Val has 3,425 clauses. <!-- src: ARCH § Classifier validation result; § Classifier data (CUAD) -->

**The thresholds were tuned on the same val split they are scored on, so every number in this chapter is optimistic. There is no held-out test score:** on 2026-12-18 the decision was val-only, with no retraining. The CUAD test split was not read or scored. <!-- src: ARCH § Classifier validation result -->

## 5.3 Results

| model | run (epoch) | macro-F1 (≥ 1 val pos, 40) | macro-F1 (tuned, 33) | micro-F1 | check |
|---|---|---|---|---|---|
| legal-bert-base-uncased | legalbert (5) | 0.607 | 0.697 | 0.680 | recomputed, byte-identical to CSV |
| deberta-v3-base | deberta2 (5) | 0.530 | 0.629 | 0.620 | recomputed, byte-identical to CSV |
| TF-IDF + logistic regression | baseline | 0.579 | 0.672 | 0.689 | CSV only, not recomputed |

Table 5.2: Validation results. <!-- src: ARCH § Classifier validation result -->

"Recomputed" means the repository's `val_report` was run again on the saved validation probabilities, and its output matched the stored CSV byte for byte. The baseline has no saved probabilities file, so its CSV could not be recomputed.

| comparison | macro-F1 (≥ 1 val pos) | macro-F1 (tuned) | micro-F1 |
|---|---|---|---|
| legal-bert − DeBERTa | +0.076 | +0.068 | +0.060 |
| legal-bert − TF-IDF | +0.028 | +0.025 | −0.008 |

Table 5.3: Differences, from unrounded values. <!-- src: ARCH § Classifier validation result -->

**Decision margin.** legal-bert was to be preferred only if it beat each comparator by at least 0.03 macro-F1 (≥ 1 val positive). This is a decision margin set in the project handoff of 2026-12-18. It was not recorded in the repository before the validation results existed, so it cannot be shown to be pre-registered. <!-- src: ARCH § Classifier validation result -->

- Against DeBERTa, legal-bert clears the margin: +0.076 macro-F1.
- Against TF-IDF it does not: +0.028 is below 0.03, so the gain over the baseline is small. TF-IDF also has the higher micro-F1 (0.689 vs 0.680).

**Low-support classes.** Eight classes have fewer than 5 val positives and keep the fixed 0.5 threshold (val positives in brackets): Affiliate License-Licensor (1), Most Favored Nation (3), No-Solicit Of Customers (0), Non-Disparagement (4), Price Restrictions (4), Source Code Escrow (1), Third Party Beneficiary (2), Unlimited/All-You-Can-Eat-License (1). Their per-class F1 rests on very few examples. <!-- src: ARCH § Classifier validation result -->

Figure 5.1 (optional): per-class val F1 for the three models, copied from results/legalbert_val.csv, results/deberta2_val.csv and results/baseline_val.csv (local, hashes in ARCH § Classifier validation result).

<!-- GAP: no learning-curve figure. Per-epoch metrics are not recorded in any document; making one needs scripts/eval_val_probs.py --all-epochs, a recomputation not approved for the report. -->

## 5.4 Discussion

On validation, legal-bert is clearly better than DeBERTa-v3 and only marginally better than TF-IDF on macro-F1, and slightly worse on micro-F1. Because the thresholds were tuned on the scoring split and there is no test score, these numbers rank the models on one split and do not estimate performance on unseen contracts. The classifier is also not wired into a pipeline: the repository has no inference path for it (Chapter 3.5).
