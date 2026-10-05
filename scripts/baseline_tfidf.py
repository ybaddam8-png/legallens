"""TF-IDF + one-vs-rest logistic regression on train; thresholds tuned on val; scored on val.

Never touches test. Thresholds are tuned and scored on the same val split, so the numbers are
optimistic. Writes results/baseline_val.csv.
"""

import csv
import json
import sys

import numpy as np
from prep_cuad import OUT, cuad, rehydrate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from legallens.config.settings import load_settings
from legallens.stages.classify.prep_cuad import downsample_zero
from legallens.stages.classify.thresholds import MIN_TUNE_POSITIVES, f1_score, tune_thresholds

RESULT = cuad.ROOT / "results" / "baseline_val.csv"
FIELDS = ["category", "train_pos", "val_pos", "tuned", "threshold", "precision", "recall", "f1"]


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
    thresholds, tuned = tune_thresholds(y_val, scores)
    pred = scores >= thresholds
    natural = np.array([r["labels"] for r in train_all]).sum(axis=0)
    rows, tp_all, fp_all, fn_all = [], 0, 0, 0
    for j, name in enumerate(categories):
        truth = y_val[:, j] == 1
        tp, fp, fn = int((truth & pred[:, j]).sum()), int((~truth & pred[:, j]).sum()), int(
            (truth & ~pred[:, j]).sum()
        )
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        rows.append({
            "category": name, "train_pos": int(natural[j]), "val_pos": int(truth.sum()),
            "tuned": bool(tuned[j]), "threshold": float(thresholds[j]),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0, "f1": f1_score(truth, pred[:, j]),
        })
    supported = [r["f1"] for r in rows if r["val_pos"] >= 1]
    tuned_f1 = [r["f1"] for r in rows if r["tuned"]]
    macro_all, macro_tuned = float(np.mean(supported)), float(np.mean(tuned_f1))
    micro = 2 * tp_all / (2 * tp_all + fp_all + fn_all)
    summary = [("__macro_all_val_pos>=1__", macro_all), ("__macro_tuned__", macro_tuned),
               ("__micro__", micro)]
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with RESULT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerows({"category": name, "f1": value} for name, value in summary)
    few = sum(r["val_pos"] < MIN_TUNE_POSITIVES for r in rows)
    print(f"macro-F1 (classes with >=1 val positive, {len(supported)}): {macro_all:.3f}")
    print(f"macro-F1 (tuned classes only, {len(tuned_f1)}): {macro_tuned:.3f}")
    print(f"micro-F1: {micro:.3f}")
    print(f"classes with < {MIN_TUNE_POSITIVES} val positives: {few} (threshold fixed at 0.5)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
