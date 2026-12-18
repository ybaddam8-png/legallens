# V2 verifier pre-registration (written 2026-12-18, before any V2 model scored any claim)

Motivation: V1 (DeBERTa-v3-base-mnli-fever-anli) has AUC-ROC 0.588 on dev for "unsupported" (scripts/diagnose_verifier_dev.py). The V1 eval result had already been seen when V2 was decided; V2 is a second look at the same eval set and is reported as such.

Candidates (max 2): lytang/MiniCheck-Flan-T5-Large, lytang/MiniCheck-DeBERTa-v3-Large. No other model is tried.
Data for selection: dev claims only (data/gold/claims_dev.jsonl, 273 scored). Eval and CUAD test are not read.
Selection rule: highest dev AUC-PR for "unsupported". Ties go to the smaller model.
Go/no-go bar: the selected model must reach dev AUC-ROC >= 0.70 (a judgment call, set now, not derived). If not, V2 is not run on eval; the report presents V1 plus this negative result.
Threshold rule (V2): one threshold on the model's unsupported score, chosen on dev to maximise F1 of "unsupported". No abstain. This differs from V1's rule (max precision subject to recall >= 0.90), which fell to its corner. The change is disclosed.
Eval: V2 is run on eval once. V1 and V2 are both reported.
Ablation: re-run only if V2 passes the bar. Needs new live LLM calls and new hand labels.
Hard stop: 22 Dec 2026. After that the report goes out with whatever exists.
No LLM-as-judge. No re-tuning of V1.

Addendum (before any V2 scoring): V2 scores use MiniCheck's native chunking on the whole clause (500 words for Flan-T5, 400 tokens for DeBERTa), claims are not split into sentences, and the unsupported score is 1 - P(supported), the maximum over chunks. Our 214-word windows are not used. punkt_tab and punkt are the only NLTK data downloaded; punkt is downloaded only to satisfy minicheck's import-time check and is not used for splitting.

## Addendum 2 (2026-12-18, before any V2 eval run): deviation
Result of dev screening: MiniCheck-Flan-T5-Large selected (dev AUC-PR 0.664); dev AUC-ROC 0.685 did NOT meet the pre-registered bar of 0.70.
Deviation, decided after seeing the dev numbers and with V1's eval result already known: Flan-T5 is evaluated on eval ONCE, as an exploratory result, not as a pre-registered success. Threshold: one threshold chosen on dev to maximise F1 of "unsupported", written to its own config before eval is read. No abstain. V1 and V2 are reported side by side with clause-level bootstrap CIs. DeBERTa is not run on eval. The regeneration ablation is not re-run unless the eval result is clearly better than V1 (decided then, and recorded).

## Addendum 3 (2026-12-18, before any combined-score computation): V3 combiner, dev only
Eval was already seen twice (V1, V2); any eval use of V3 is a third look and will be reported as exploratory.
V3: logistic regression (L2, C=1.0, features standardised inside each fold, no hyperparameter search) on [1-e, k] from the V1 dev scores (results/verifier_dev_scores.csv) and [1-p_supported] from the T5 dev scores (results/verifier_v2_dev_flan-t5-large.csv).
Evaluation: 5-fold cross-validation on dev only, folds grouped by clause, seed 42. Metrics: out-of-fold AUC-ROC and AUC-PR, and out-of-fold precision at recall 0.5 and 0.7.
Bar: out-of-fold AUC-ROC >= 0.70. If not met, stop and record a negative result; no eval run.
If met: a further addendum will fix the threshold rule and the eval use BEFORE eval is touched.
Models are not re-run; claims_eval.jsonl and the CUAD test split are not read. Hard stop 22 Dec 2026.
