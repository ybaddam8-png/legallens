import numpy as np

from legallens.stages.classify.thresholds import tune_thresholds


def test_tunes_only_classes_with_five_val_positives() -> None:
    y = np.zeros((20, 2), dtype=int)
    y[:6, 0] = 1
    y[:4, 1] = 1
    scores = np.where(y == 1, 0.9, 0.1)
    thresholds, tuned = tune_thresholds(y, scores)
    assert tuned.tolist() == [True, False]
    assert 0.1 < thresholds[0] <= 0.9 and thresholds[1] == 0.5


def test_class_without_positives_stays_at_default() -> None:
    thresholds, tuned = tune_thresholds(np.zeros((5, 1), dtype=int), np.full((5, 1), 0.3))
    assert thresholds.tolist() == [0.5] and tuned.tolist() == [False]
