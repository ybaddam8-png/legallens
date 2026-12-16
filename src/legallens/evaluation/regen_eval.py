"""Three-arm ablation on the pool's eval clauses. Truth is the human label, never a verdict.

Arms: no_verifier (round 0 as is), flag_only (round 0 with verdicts; scored three ways), and
regenerate (the F9 loop). Prints counts and rates only, never claim or clause text.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from legallens.domain.errors import VerifierConfigError
from legallens.domain.models import Label
from legallens.evaluation import regen_score as sc
from legallens.evaluation.regen_labels import Key, require_labels
from legallens.evaluation.retrieval_stats import resample_indices
from legallens.pipeline.regenerate import ClauseRegen, RegenSteps, group_clauses, regenerate_clause
from legallens.stages.claims.records import PoolRow, Verdict
from legallens.stages.regenerate.loop import Shown, Verify

ARMS = ("no_verifier", "flag_only_all", "flag_only_supported_shown", "flag_only_flagged",
        "regenerate")
VIEWS = ("all_clauses", "regenerated_clauses_only")
SPLIT = "eval"


class ClauseOutcome(NamedTuple):
    rows: list[PoolRow]  # round 0 rows of the clause
    regen: ClauseRegen


class ArmRow(NamedTuple):
    view: str
    arm: str
    n_clauses: int
    totals: dict[str, int]
    rate: sc.RateCI
    diff_vs_no_verifier: sc.RateCI


def build_outcomes(
    pool_rows: Sequence[PoolRow], steps: RegenSteps, verify: Verify, max_retries: int
) -> list[ClauseOutcome]:
    return [ClauseOutcome(rows, regenerate_clause(rows, steps, verify, max_retries))
            for rows in group_clauses(pool_rows, SPLIT)]


def arm_shown(arm: str, o: ClauseOutcome) -> tuple[list[Shown], int]:
    """(displayed claims, claims the arm dropped) for one clause."""
    result = o.regen.result
    r0 = result.rounds[0]
    all0 = [Shown(c, v) for c, v in zip(r0.claims, r0.verdicts, strict=True)]
    if arm == "regenerate":
        last = result.rounds[result.shown_round]
        return list(result.shown), len(last.claims) - len(result.shown)
    if arm == "flag_only_supported_shown":
        return [s for s in all0 if s.verdict is Label.SUPPORTED], 0
    if arm == "flag_only_flagged":
        return [s for s in all0 if s.verdict is not Label.SUPPORTED], 0
    return all0, 0


def all_displayed(outcomes: Sequence[ClauseOutcome]) -> list[tuple[PoolRow, str]]:
    return [(o.rows[0], s.claim) for o in outcomes for arm in ARMS for s in arm_shown(arm, o)[0]]


def arm_counts(
    outcomes: Sequence[ClauseOutcome], labels: dict[Key, Verdict]
) -> dict[str, NDArray[np.float64]]:
    out: dict[str, NDArray[np.float64]] = {}
    for arm in ARMS:
        rows = []
        for o in outcomes:
            shown, removed = arm_shown(arm, o)
            r0 = o.regen.result.rounds[0].claims
            rows.append(sc.clause_counts(o.rows[0].clause_sha256, shown, r0, (labels, removed)))
        out[arm] = np.array(rows, dtype=float)
    return out


def evaluate(
    outcomes: Sequence[ClauseOutcome], labels: dict[Key, Verdict], seed: int
) -> list[ArmRow]:
    """Fails with RegenLabelError if any displayed claim lacks a label."""
    require_labels(labels, all_displayed(outcomes))
    counts = arm_counts(outcomes, labels)
    regenerated = np.array([o.regen.result.retries_used > 0 for o in outcomes])
    report: list[ArmRow] = []
    for view, mask in zip(VIEWS, (np.ones_like(regenerated), regenerated), strict=True):
        n = int(mask.sum())
        if n == 0:
            continue
        idx = resample_indices(n, seed)
        part = {arm: c[mask] for arm, c in counts.items()}
        for arm in ARMS:
            totals = {k: int(part[arm][:, i].sum()) for i, k in enumerate(sc.COLUMNS)}
            report.append(ArmRow(view, arm, n, totals, sc.rate_ci(part[arm], idx),
                                 sc.paired_rate_diff(part[arm], part["no_verifier"], idx)))
    return report


class Summary(NamedTuple):
    clauses: int
    regenerated: int
    partially_verified: int
    retries_used: int


def summarize(outcomes: Sequence[ClauseOutcome]) -> Summary:
    results = [o.regen.result for o in outcomes]
    return Summary(len(results), sum(r.retries_used > 0 for r in results),
                   sum(r.partially_verified for r in results), sum(r.retries_used for r in results))


def refuse_dev_claims(pool_rows: Sequence[PoolRow], dev_claim_ids: Sequence[str]) -> None:
    shared = {r.claim_id for r in pool_rows if r.split == SPLIT} & set(dev_claim_ids)
    if shared:
        raise VerifierConfigError(f"refusing: {len(shared)} eval claim(s) were used for tuning")

