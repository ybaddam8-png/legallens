"""Dev-only diagnostic of the V3 combiner (docs/v2_preregistration.md, addendum 3; descriptive).

Logistic regression (L2, C=1.0, standardised inside each fold, no hyperparameter search) on
[1-e, k] from the V1 dev scores and [1-p_supported] from the T5 dev scores, joined by claim id.
5-fold cross-validation on dev, folds grouped by clause (clause_key, as in the bootstrap),
seed 42. Prints out-of-fold AUC-ROC, AUC-PR (average precision) and precision at recall 0.5
and 0.7, plus the single-feature AUC-ROCs. No final model, no threshold, nothing written.
claims_dev.jsonl is read only for ids, labels and the clause key; the eval file is never read:
inputs are refused by the frozen eval sha256 and must carry exactly the recorded dev ids.
"""

import argparse
import csv
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from diagnose_verifier_dev import DEV, FROZEN_EVAL_SHA256, precision_at_recall, require_dev, sha256
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tune_v2_threshold import require_dev_scores

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import THRESHOLDS, clause_key, pinned_revision, read_claims
from legallens.stages.verify.thresholds import load_config

V1_SCORES = ROOT / "results" / "verifier_dev_scores.csv"
T5_SCORES = ROOT / "results" / "verifier_v2_dev_flan-t5-large.csv"
SEED = 42
N_FOLDS = 5
RECALLS = (0.5, 0.7)

Columns = tuple[list[str], list[int], dict[str, list[float]]]


def refuse_eval_hash(data: bytes, name: str) -> None:
    if sha256(data) == FROZEN_EVAL_SHA256:
        raise VerifierConfigError(f"refusing: {name} is the eval claims file")


def read_csv(data: bytes, cols: Sequence[str]) -> Columns:
    rows = list(csv.DictReader(data.decode().splitlines()))
    if any(r["unsupported"] not in ("0", "1") for r in rows):
        raise VerifierConfigError("refusing: unsupported column must be 0 or 1")
    return ([r["id"] for r in rows], [int(r["unsupported"]) for r in rows],
            {c: [float(r[c]) for r in rows] for c in cols})


def load_scores(path: Path, cols: Sequence[str], dev_ids: Sequence[str],
                dev_y: Sequence[int], thresholds: Path) -> dict[str, list[float]]:
    """One CSV, guarded, reordered to the dev order; labels must match the dev file."""
    data = path.read_bytes()
    refuse_eval_hash(data, path.name)
    ids, y, vals = read_csv(data, cols)
    require_dev_scores(data, ids, y, load_config(thresholds, pinned_revision()).dev)
    if sorted(ids) != sorted(dev_ids):
        raise VerifierConfigError(f"refusing: {path.name} ids differ from the non-skip dev ids")
    where = {cid: i for i, cid in enumerate(ids)}
    if any(y[where[cid]] != g for cid, g in zip(dev_ids, dev_y, strict=True)):
        raise VerifierConfigError(f"refusing: {path.name} labels differ from the dev labels")
    return {c: [v[where[cid]] for cid in dev_ids] for c, v in vals.items()}


def load_inputs(dev: Path, v1: Path, t5: Path, thresholds: Path
                ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Features [1-e, k, 1-p_supported], labels and clause keys of the non-skip dev claims."""
    data = dev.read_bytes()
    refuse_eval_hash(data, dev.name)
    rows = read_claims(data)
    require_dev(data, rows, load_config(thresholds, pinned_revision()))
    kept = [r for r in rows if r.label != "skip"]
    ids = [r.id for r in kept]
    y = [int(r.label == "unsupported") for r in kept]
    s1 = load_scores(v1, ("e", "k"), ids, y, thresholds)
    s2 = load_scores(t5, ("p_supported",), ids, y, thresholds)
    x = np.column_stack([1.0 - np.array(s1["e"]), s1["k"], 1.0 - np.array(s2["p_supported"])])
    return x, np.array(y), [clause_key(r.clause_text) for r in kept]


def split_folds(x: np.ndarray, keys: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(x, groups=keys))


def oof_scores(x: np.ndarray, y: np.ndarray, folds: Sequence[tuple[np.ndarray, np.ndarray]]
               ) -> np.ndarray:
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
    return np.asarray(cross_val_predict(pipe, x, y, cv=folds, method="predict_proba"))[:, 1]


def report(x: np.ndarray, y: np.ndarray, keys: Sequence[str]) -> list[str]:
    folds = split_folds(x, keys)
    s = oof_scores(x, y, folds)
    k = np.array(keys)
    yl, sl = y.tolist(), s.tolist()
    lines = [f"n={len(y)} unsupported={int(y.sum())} supported={int(len(y) - y.sum())} "
             f"base_rate={y.mean():.3f} clauses={len(set(keys))}"]
    lines += [f"fold {i}: n={len(te)} unsupported={int(y[te].sum())} clauses={len(set(k[te]))}"
              for i, (_, te) in enumerate(folds)]
    lines.append(f"combined out-of-fold: auc_roc={roc_auc_score(y, s):.3f} "
                 f"auc_pr_ap={average_precision_score(y, s):.3f} "
                 + " ".join(f"p@r{r}={precision_at_recall(yl, sl, r):.3f}" for r in RECALLS))
    names = ("1-e", "k", "1-p_supported")
    lines.append("single-feature auc_roc (all dev): " + " ".join(
        f"{n}={roc_auc_score(y, x[:, j]):.3f}" for j, n in enumerate(names)))
    return lines


def run(dev: Path, v1: Path, t5: Path, thresholds: Path) -> int:
    x, y, keys = load_inputs(dev, v1, t5, thresholds)
    print("\n".join(report(x, y, keys)))
    return 0


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, default=DEV)
    args = p.parse_args()
    try:
        return run(args.dev, V1_SCORES, T5_SCORES, THRESHOLDS)
    except (VerifierConfigError, OSError, KeyError) as exc:
        print(f"STOP: {exc}")
    except ValueError as exc:  # pydantic messages can echo row text; print the type only
        print(f"STOP: {type(exc).__name__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
