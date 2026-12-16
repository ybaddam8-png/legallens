# Labeling guidelines: claim pool

Tool: `python scripts/label_claims.py --annotator NAME`. One clause and one claim are shown at a time.

- You judge the claim against the CLAUSE only. You never see the summary, the generator, or any model output.
- **supported** (`s`) = the clause states or directly entails everything the claim says, including numbers, durations, parties and conditions.
- **unsupported** (`u`) = any part of the claim is contradicted by the clause OR is not stated in the clause, even if plausible. Outside knowledge does not count.
- **skip** (`x`) = the claim is too vague to judge, the clause text is garbled, or you cannot decide within about 30 seconds. Skips are counted and the skip rate is reported, never hidden.

Keys: `b` goes back one claim (the earlier answer is shown and can be replaced), `q` saves and quits. Every answer is saved at once; run the same command again to resume.

Clause text is the canonical normalized text (quotes and dashes folded, whitespace collapsed), which is what the verifier sees. Raw offsets are stored in `clause_span_raw`.

Double labeling for Cohen's kappa: after `--freeze`, one person runs `--make-subset 60`; everyone then labels with `--subset data/gold/kappa_subset_ids.json`.
