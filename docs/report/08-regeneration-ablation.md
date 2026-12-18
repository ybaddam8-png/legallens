# 8. Regeneration ablation

<!-- Sources: ARCH § Regeneration loop and ablation (F9), § Regeneration ablation result (F9), § Verifier evaluation result (F8), § V2 verifier screening and exploratory eval, § Known data limitations; results/regen_eval.md (local, sha256 recorded in ARCH). ARCH = ARCHITECTURE.md. -->

The question: when the V1 verifier flags a claim as unsupported and the summary is regenerated, do fewer unsupported claims reach the reader? Measured against human labels, regeneration gave no measurable reduction. Every paired interval includes zero, so this is a null result.

## 8.1 Regeneration loop

- **Round 0** is the frozen claim pool. It is never regenerated. <!-- src: ARCH § Regeneration loop and ablation (F9) -->
- **Retries.** A clause gets a retry only while its last valid round contains a claim that V1 calls unsupported, with at most 2 retries. Abstain never triggers a retry; abstained claims are kept and flagged. An empty or claimless retry still uses up a retry. <!-- src: ARCH § Regeneration loop and ablation (F9) -->
- **Inputs.** The generator receives the clause, the previous summary and the failing claims (prompt file `configs/prompts/regenerate_v1.txt`, whose sha256 is stored on new rows). The decomposer receives the summary only. Both use the same models as the claim pool (Chapter 4.3). <!-- src: ARCH § Regeneration loop and ablation (F9) -->
- **What is shown.** The claims of the last valid round minus those V1 calls unsupported; if no retry produced a valid round, round 0 minus its unsupported claims. A clause is marked `partially_verified` when claims were dropped. <!-- src: ARCH § Regeneration loop and ablation (F9) -->
- **Calls.** A full run makes at most 128 live calls (32 eval clauses × 2 retries × 2 calls: 64 local, 64 Gemini). The evaluation itself runs in replay and makes none. <!-- src: ARCH § Regeneration loop and ablation (F9) -->
- **Labels.** New claims were labelled by hand. A new claim whose clause sha256 and normalised text equal an already labelled claim reuses that label. <!-- src: ARCH § Regeneration loop and ablation (F9) -->

## 8.2 Arms and statistic

Round-0 verdicts come from V1, run on each round-0 claim against its clause during the ablation. <!-- src: regenerate.py -->

- `no_verifier`: all round-0 claims are shown, as they are. <!-- src: regen_eval.py -->
- `flag_only_all`: all round-0 claims are shown, with V1's verdicts as flags. The displayed set and the scoring are the same as `no_verifier`, so its rate is identical by construction. <!-- src: regen_eval.py; test_regen_eval.py -->
- `flag_only_supported_shown`: only the round-0 claims that V1 calls supported are shown. <!-- src: regen_eval.py; test_regen_eval.py -->
- `flag_only_flagged`: only the round-0 claims that V1 does not call supported, that is, unsupported or abstain. On eval V1 made no abstain call, so these are V1's unsupported calls. <!-- src: regen_eval.py; test_regen_eval.py; ARCH § Verifier evaluation result (F8) (abstain=0) -->
- `regenerate`: the claims shown after the loop in 8.1: those of the last valid round that V1 does not call unsupported (abstain claims are kept). Its "removed" count is the number of claims in that last valid round that V1 calls unsupported. <!-- src: regen_eval.py; loop.py; test_regen_eval.py -->

The rate is the number of human-unsupported claims divided by the number of displayed non-skip claims. Intervals are 95% percentile bootstrap intervals, resampled by clause, 1,000 resamples, seed 42. Each arm is also compared with `no_verifier` as a paired difference. <!-- src: ARCH § Regeneration loop and ablation (F9) -->

The run happened once, in replay, with V1's thresholds frozen; it made no LLM or network calls. <!-- src: ARCH § Regeneration ablation result (F9) -->

## 8.3 Results

Run summary: 32 clauses, 27 regenerated, 23 partially verified, 52 retries used. The eval labels contain no skips. <!-- src: ARCH § Regeneration ablation result (F9) -->

| arm | displayed | unsupported | rate [95% CI] | removed | empty clauses | diff vs no_verifier [95% CI] |
|---|---|---|---|---|---|---|
| no_verifier | 159 | 38 | 0.239 [0.164, 0.319] | 0 | 0 | — |
| flag_only_all | 159 | 38 | 0.239 [0.164, 0.319] | 0 | 0 | 0.000 [0.000, 0.000] |
| flag_only_supported_shown | 71 | 13 | 0.183 [0.071, 0.319] | 0 | 6 | −0.056 [−0.143, 0.036] |
| flag_only_flagged | 88 | 25 | 0.284 [0.173, 0.384] | 0 | 5 | +0.045 [−0.028, 0.120] |
| regenerate | 75 | 21 | 0.280 [0.143, 0.448] | 79 | 8 | +0.041 [−0.071, 0.190] |

Table 8.1: All 32 eval clauses. <!-- src: ARCH § Regeneration ablation result (F9), all_clauses rows -->

| arm | displayed | unsupported | rate [95% CI] | diff vs no_verifier [95% CI] |
|---|---|---|---|---|
| no_verifier | 140 | 33 | 0.236 [0.158, 0.317] | — |
| flag_only_supported_shown | 52 | 8 | 0.154 [0.055, 0.279] | −0.082 [−0.173, 0.027] |
| flag_only_flagged | 88 | 25 | 0.284 [0.185, 0.390] | +0.048 [−0.014, 0.111] |
| regenerate | 56 | 16 | 0.286 [0.133, 0.492] | +0.050 [−0.086, 0.239] |

Table 8.2: The 27 regenerated clauses only. `flag_only_all` equals `no_verifier` and is omitted. <!-- src: ARCH § Regeneration ablation result (F9), regenerated_clauses_only rows -->

| arm | retained vs round 0 | supported claims lost |
|---|---|---|
| flag_only_supported_shown | 0.447 | 63 |
| flag_only_flagged | 0.553 | 58 |
| regenerate | 0.472 | 67 |

Table 8.3: What each filtering arm costs, all 32 clauses. <!-- src: ARCH § Regeneration ablation result (F9), all_clauses rows -->

## 8.4 Findings

- **Null result.** Every paired-difference interval includes zero, in both views, and no resamples were dropped. Regeneration gave no measurable reduction in the rate of unsupported claims. <!-- src: ARCH § Regeneration ablation result (F9) -->
- **Regenerate.** The point estimate is higher than without verification: 0.280 against 0.239, a paired difference of +0.041 [−0.071, 0.190]. The arm shows 75 of 159 claims, removes 79 and leaves 8 clauses empty. <!-- src: ARCH § Regeneration ablation result (F9) -->
- **Showing only V1-supported claims.** The point estimate is lower (0.183), but the paired interval [−0.143, 0.036] includes zero. This arm discards 63 human-supported claims and leaves 6 clauses empty. It is not evidence that filtering works. <!-- src: ARCH § Regeneration ablation result (F9) -->
- **The flagged claims.** The claims V1 flags have a rate of 0.284, which is V1's eval precision (Chapter 7.3), against a base rate of 0.239. <!-- src: ARCH § Regeneration ablation result (F9); ARCH § Verifier evaluation result (F8) -->

## 8.5 Limits

- The loop is driven by V1, whose precision for "unsupported" does not demonstrably beat flagging at random (Chapter 7.6). A loop driven by this signal is not expected to remove unsupported claims selectively. <!-- src: ARCH § V2 verifier screening and exploratory eval -->
- The ablation was not re-run with V2. Under the pre-registration it would be re-run only if V2 passed the bar, and V2 did not. <!-- src: docs/v2_preregistration.md (Ablation line, addendum 2); ARCH § V2 verifier screening and exploratory eval -->
- Round-0 and regenerated claims were labelled by the same single annotator, who also built the system. <!-- src: ARCH § Known data limitations -->
- The claims come from Gemini decomposing qwen2.5:3b summaries (Chapter 4.3), and 18 of 92 pool clauses start mid-sentence. <!-- src: ARCH § Known data limitations -->
- 32 clauses and 159 round-0 claims give wide intervals. <!-- src: ARCH § Regeneration ablation result (F9) -->
