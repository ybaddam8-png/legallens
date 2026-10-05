import csv
from pathlib import Path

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


FIELDS = ["category", "train_pos", "val_pos", "tuned", "threshold", "precision", "recall", "f1"]
SUMMARY = ("__macro_all_val_pos>=1__", "__macro_tuned__", "__micro__")


def val_report(
    y: NDArray[np.int_],
    scores: NDArray[np.float64],
    categories: list[str],
    train_pos: NDArray[np.int_],
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Per-class table and summary for val scores, thresholds tuned on the same val (optimistic).

    Macro-F1 is reported over classes with >= 1 val positive (headline) and over tuned classes.
    """
    thresholds, tuned = tune_thresholds(y, scores)
    pred = scores >= thresholds
    rows: list[dict[str, object]] = []
    totals = np.zeros(3, dtype=int)  # tp, fp, fn
    supported: list[float] = []
    tuned_f1: list[float] = []
    for j, name in enumerate(categories):
        truth = y[:, j] == 1
        tp, fp = int((truth & pred[:, j]).sum()), int((~truth & pred[:, j]).sum())
        fn = int((truth & ~pred[:, j]).sum())
        totals += (tp, fp, fn)
        f1 = f1_score(truth, pred[:, j])
        if truth.any():
            supported.append(f1)
        if tuned[j]:
            tuned_f1.append(f1)
        rows.append({
            "category": name, "train_pos": int(train_pos[j]), "val_pos": int(truth.sum()),
            "tuned": bool(tuned[j]), "threshold": float(thresholds[j]),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "f1": f1,
        })
    tp, fp, fn = (int(v) for v in totals)
    values = (float(np.mean(supported)), float(np.mean(tuned_f1)), 2 * tp / (2 * tp + fp + fn))
    summary = dict(zip(SUMMARY, values, strict=True))
    return rows, summary


def write_report(path: Path, rows: list[dict[str, object]], summary: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerows({"category": name, "f1": value} for name, value in summary.items())
