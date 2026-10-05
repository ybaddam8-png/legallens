"""TF-IDF + one-vs-rest logistic regression on train; thresholds tuned on val; scored on val.

Never touches test. Thresholds are tuned and scored on the same val split, so the numbers are
optimistic. Writes results/baseline_val.csv.
"""

import json
import sys

import numpy as np
from prep_cuad import OUT, cuad, rehydrate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from legallens.config.settings import load_settings
from legallens.stages.classify.prep_cuad import downsample_zero
from legallens.stages.classify.thresholds import (
    MIN_TUNE_POSITIVES,
    SUMMARY,
    val_report,
    write_report,
)

RESULT = cuad.ROOT / "results" / "baseline_val.csv"


def class_scores(x_train, y_train, x_val):  # type: ignore[no-untyped-def]
    """One balanced logistic regression per class; no train positives means constant zero."""
    scores = np.zeros((x_val.shape[0], y_train.shape[1]))
    for j in range(y_train.shape[1]):
        if y_train[:, j].sum():
            model = LogisticRegression(class_weight="balanced", solver="liblinear")
            scores[:, j] = model.fit(x_train, y_train[:, j]).predict_proba(x_val)[:, 1]
    return scores


def main() -> int:
    categories = json.loads((OUT / "categories.json").read_text())
    train_all, val = rehydrate("train"), rehydrate("val")
    train = downsample_zero(train_all, load_settings().random_seed)
    print(f"train {len(train_all)} -> {len(train)} clauses (3:1 zero downsample); val {len(val)}")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    x_train = vectorizer.fit_transform(r["text"] for r in train)
    x_val = vectorizer.transform(r["text"] for r in val)
    y_train = np.array([r["labels"] for r in train])
    y_val = np.array([r["labels"] for r in val])
    scores = class_scores(x_train, y_train, x_val)
    natural = np.array([r["labels"] for r in train_all]).sum(axis=0)
    rows, summary = val_report(y_val, scores, categories, natural)
    write_report(RESULT, rows, summary)
    tuned_n = sum(bool(r["tuned"]) for r in rows)
    supported = int((y_val.sum(axis=0) >= 1).sum())
    few = int((y_val.sum(axis=0) < MIN_TUNE_POSITIVES).sum())
    print(f"macro-F1 (classes with >=1 val positive, {supported}): {summary[SUMMARY[0]]:.3f}")
    print(f"macro-F1 (tuned classes only, {tuned_n}): {summary[SUMMARY[1]]:.3f}")
    print(f"micro-F1: {summary[SUMMARY[2]]:.3f}")
    print(f"classes with < {MIN_TUNE_POSITIVES} val positives: {few} (threshold fixed at 0.5)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
