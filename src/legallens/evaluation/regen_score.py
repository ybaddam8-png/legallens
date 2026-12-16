"""Per-clause counts for each arm and clause-level bootstrap of the hallucination rate."""

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from legallens.evaluation.regen_labels import Key
from legallens.evaluation.retrieval_stats import HIGH, LOW
from legallens.stages.claims.records import Verdict
from legallens.stages.regenerate.keys import claim_key
from legallens.stages.regenerate.loop import Shown

COLUMNS = ("displayed", "scored", "unsupported", "supported", "removed", "round0_n",
           "round0_supported", "empty")
D, SCORED, UNSUP, SUP, REMOVED, R0N, R0SUP, EMPTY = range(len(COLUMNS))


class RateCI(NamedTuple):
    rate: float
    low: float
    high: float
    dropped: int  # resamples whose denominator was 0


def clause_counts(
    clause_sha: str,
    shown: Sequence[Shown],
    round0: Sequence[str],
    ctx: tuple[Mapping[Key, Verdict], int],
) -> list[int]:
    """One clause under one arm. ctx = (labels, claims removed by the arm). Skips are displayed
    but never scored; a missing label raises KeyError, so call require_labels first."""
    labels, removed = ctx
    got = [labels[claim_key(clause_sha, s.claim)] for s in shown]
    r0 = [labels[claim_key(clause_sha, c)] for c in round0]
    return [len(shown), sum(g != "skip" for g in got), got.count("unsupported"),
            got.count("supported"), removed, len(round0), r0.count("supported"),
            int(not shown)]


def _rates(num: NDArray[np.float64], den: NDArray[np.float64], idx: NDArray[np.int_]
           ) -> NDArray[np.float64]:
    n, d = num[idx].sum(axis=1), den[idx].sum(axis=1)
    out = np.full(n.shape, np.nan)
    np.divide(n, d, out=out, where=d > 0)
    return out


def rate_ci(counts: NDArray[np.float64], idx: NDArray[np.int_]) -> RateCI:
    """counts: (clauses, len(COLUMNS)). Ratio of sums over clauses resampled together."""
    total = counts[:, SCORED].sum()
    rate = float(counts[:, UNSUP].sum() / total) if total else float("nan")
    r = _rates(counts[:, UNSUP], counts[:, SCORED], idx)
    ok = r[~np.isnan(r)]
    if not ok.size:
        return RateCI(rate, float("nan"), float("nan"), len(r))
    return RateCI(rate, float(np.percentile(ok, LOW)), float(np.percentile(ok, HIGH)),
                  len(r) - ok.size)


def paired_rate_diff(a: NDArray[np.float64], b: NDArray[np.float64], idx: NDArray[np.int_]
                     ) -> RateCI:
    """rate(a) minus rate(b) on the same resamples; resamples undefined for either are dropped."""
    ra = _rates(a[:, UNSUP], a[:, SCORED], idx)
    rb = _rates(b[:, UNSUP], b[:, SCORED], idx)
    diff = ra - rb
    ok = diff[~np.isnan(diff)]
    observed = rate_ci(a, idx).rate - rate_ci(b, idx).rate
    if not ok.size:
        return RateCI(observed, float("nan"), float("nan"), len(diff))
    return RateCI(observed, float(np.percentile(ok, LOW)), float(np.percentile(ok, HIGH)),
                  len(diff) - ok.size)
