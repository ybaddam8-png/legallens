"""Bootstrap confidence intervals over queries. Pure numpy; resamples are shared across calls."""

import numpy as np
from numpy.typing import NDArray

RESAMPLES = 1000
LOW, HIGH = 2.5, 97.5


def resample_indices(n: int, seed: int, resamples: int = RESAMPLES) -> NDArray[np.int_]:
    """(resamples, n) query indices drawn with replacement. Reuse the SAME array for every
    arm and metric so differences between arms are paired."""
    if n < 1:
        raise ValueError("need at least one query")
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def mean_ci(values: NDArray[np.float64], idx: NDArray[np.int_]) -> tuple[float, float, float]:
    """(observed mean, 2.5th, 97.5th percentile of the resampled means)."""
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(means, LOW)), float(np.percentile(means, HIGH))


def paired_diff_ci(
    a: NDArray[np.float64], b: NDArray[np.float64], idx: NDArray[np.int_]
) -> tuple[float, float, float]:
    """a minus b over the same queries and the same resamples."""
    if a.shape != b.shape:
        raise ValueError("paired arrays differ in length")
    return mean_ci(a - b, idx)
