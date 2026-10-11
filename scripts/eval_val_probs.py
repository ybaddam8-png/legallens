"""Score Kaggle val probabilities locally: tune per-class thresholds on val, write results CSV.

Same table as results/baseline_val.csv. Thresholds are tuned and scored on the same val split, so
numbers are optimistic. Never touches test.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from legallens.config.settings import ROOT
from legallens.stages.classify.thresholds import SUMMARY, val_report, write_report

PROCESSED = ROOT / "data" / "processed"


def read_labels(split: str) -> np.ndarray:
    lines = (PROCESSED / f"{split}.jsonl").read_text().splitlines()
    return np.array([json.loads(line)["labels"] for line in lines])


def default_name(probs: Path) -> str:
    run = json.loads((probs.parent / "run.json").read_text())
    return str(run["model"]).rsplit("/", 1)[-1]


def epoch_of(path: Path) -> int:
    return int(path.stem.removeprefix("val_probs_epoch"))


def epoch_table(
    probs: Path, y_val: np.ndarray, categories: list[str], train_pos: np.ndarray
) -> int:
    """Score every val_probs_epoch*.npy next to probs. Learning-curve figure only."""
    print("per-epoch scores: learning-curve figure only. The reported epoch stays the")
    print("pre-registered best-by-progress-signal epoch (val_probs.npy). Thresholds are tuned")
    print("per epoch on val, so these are optimistic.")
    for f in sorted(probs.parent.glob("val_probs_epoch*.npy"), key=epoch_of):
        scores = np.load(f).astype(np.float64)
        if scores.shape != y_val.shape:
            print(f"STOP: {f.name} {scores.shape} does not match val labels {y_val.shape}")
            return 1
        summary = val_report(y_val, scores, categories, train_pos)[1]
        macro, micro = summary[SUMMARY[0]], summary[SUMMARY[2]]
        print(f"epoch {epoch_of(f)}: macro-F1 {macro:.3f}, micro-F1 {micro:.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probs", type=Path, help="val_probs.npy from train_classifier.py")
    parser.add_argument("--name", help="results/<name>_val.csv; default: model name in run.json")
    parser.add_argument(
        "--all-epochs", action="store_true",
        help="also print macro/micro-F1 for every val_probs_epoch*.npy in the same directory",
    )
    args = parser.parse_args(argv)
    probs = np.load(args.probs).astype(np.float64)
    y_val = read_labels("val")
    if probs.shape != y_val.shape:
        print(f"STOP: probs {probs.shape} do not match val labels {y_val.shape}")
        return 1
    categories = json.loads((PROCESSED / "categories.json").read_text())
    train_pos = read_labels("train").sum(axis=0)
    rows, summary = val_report(y_val, probs, categories, train_pos)
    out = ROOT / "results" / f"{args.name or default_name(args.probs)}_val.csv"
    write_report(out, rows, summary)
    few = int((y_val.sum(axis=0) < 5).sum())
    print(f"macro-F1 (classes with >=1 val positive): {summary[SUMMARY[0]]:.3f}")
    print(f"macro-F1 (tuned classes only): {summary[SUMMARY[1]]:.3f}")
    print(f"micro-F1: {summary[SUMMARY[2]]:.3f}")
    print(f"classes with < 5 val positives: {few}; wrote {out}")
    return epoch_table(args.probs, y_val, categories, train_pos) if args.all_epochs else 0


if __name__ == "__main__":
    sys.exit(main())
