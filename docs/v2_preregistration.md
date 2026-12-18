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
