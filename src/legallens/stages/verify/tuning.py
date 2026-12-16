"""Threshold tuning, rule pre-registered before any label exists (rule id RULE).

Maximise precision of "unsupported" subject to recall of "unsupported" >= TARGET_RECALL on dev.
If unreachable, take the highest-recall setting and report target_met=False. Ties: higher t_high,
then fewer abstains, then higher t_low, then higher t_contra. Skips are removed by the caller.
Abstain is never a positive call (see metrics.py). The grid is fixed, not data driven.
Dev is about 60 clauses and about 300 claims (not 60 claims), so the grid is deliberately coarse.
"""

from collections.abc import Sequence
from fractions import Fraction
from itertools import product
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

RULE = "max-precision-unsupported-s.t.-recall>=0.90;ties:t_high,abstain,t_low,t_contra;grid-v2"
TARGET_RECALL = Fraction(9, 10)
GRID = (0.01, 0.02, *(round(0.05 * i, 2) for i in range(1, 20)), 0.98, 0.99)


class Scored(NamedTuple):
    gold: str
    entail: float
    contra: float


class Choice(NamedTuple):
    t_high: float
    t_low: float
    t_contra: float
    target_met: bool
    precision: float
    recall: float
    n_abstain: int


def _counts(
    e: NDArray[np.float64], k: NDArray[np.float64], pos: NDArray[np.bool_], t: tuple[float, ...]
) -> tuple[int, int, int]:
    """(true positives, predicted unsupported, abstains) at thresholds (t_high, t_low, t_contra)."""
    high, low, contra = t
    supported = e >= high
    unsupported = ~supported & ((k >= contra) | (e < low))
    abstain = ~supported & ~unsupported
    return int((unsupported & pos).sum()), int(unsupported.sum()), int(abstain.sum())


def tune(scored: Sequence[Scored]) -> Choice:
    pos = np.array([s.gold == "unsupported" for s in scored])
    e = np.array([s.entail for s in scored])
    k = np.array([s.contra for s in scored])
    n_pos = int(pos.sum())
    if n_pos == 0 or n_pos == len(scored):
        raise ValueError("tuning needs both supported and unsupported dev claims")
    best: tuple[tuple[object, ...], Choice] | None = None
    for high, low, contra in product(GRID, GRID, GRID):
        if low > high:
            continue
        tp, called, abstain = _counts(e, k, pos, (high, low, contra))
        recall, precision = Fraction(tp, n_pos), Fraction(tp, called) if called else Fraction(0)
        met = recall >= TARGET_RECALL
        key = (met, precision if met else recall, precision, high, -abstain, low, contra)
        if best is None or key > best[0]:
            best = (key, Choice(high, low, contra, met, float(precision), float(recall), abstain))
    assert best is not None
    return best[1]
