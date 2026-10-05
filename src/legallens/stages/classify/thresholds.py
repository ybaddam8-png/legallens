import numpy as np
from numpy.typing import NDArray

MIN_TUNE_POSITIVES = 5
DEFAULT_THRESHOLD = 0.5
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def f1_score(truth: NDArray[np.bool_], pred: NDArray[np.bool_]) -> float:
    denom = int(truth.sum()) + int(pred.sum())
    return 2 * int((truth & pred).sum()) / denom if denom else 0.0


def tune_thresholds(
    y: NDArray[np.int_], scores: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Per-class F1-maximising threshold; classes under MIN_TUNE_POSITIVES stay at 0.5.

    Ties go to the lowest threshold. Returns (thresholds, tuned mask).
    """
    thresholds = np.full(y.shape[1], DEFAULT_THRESHOLD)
    tuned = y.sum(axis=0) >= MIN_TUNE_POSITIVES
    for j in np.flatnonzero(tuned):
        truth = y[:, j] == 1
        thresholds[j] = GRID[int(np.argmax([f1_score(truth, scores[:, j] >= t) for t in GRID]))]
    return thresholds, tuned
