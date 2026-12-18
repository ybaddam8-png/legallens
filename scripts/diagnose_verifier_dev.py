"""Dev-only diagnostic of the current verifier scores (descriptive; changes no threshold).

Scores the recorded dev claims with the pinned local NLI model and the tuned window, writes
id, gold and max entailment / max contradiction per claim to results/ (ids and numbers only),
and prints AUC-ROC, AUC-PR (average precision) and unsupported precision at fixed recall for
the scores 1 - e and k. Refuses the eval claims file by hash and by claim-id overlap.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import (
    THRESHOLDS,
    ClaimRow,
    pinned_revision,
    read_claims,
    score_rows,
)
from legallens.stages.verify.thresholds import VerifierConfig, load_config
from legallens.stages.verify.verifier import Scorer

DEV = ROOT / "data" / "gold" / "claims_dev.jsonl"
EVAL = ROOT / "data" / "gold" / "claims_eval.jsonl"
OUT = ROOT / "results" / "verifier_dev_scores.csv"
FROZEN_EVAL_SHA256 = "c82240e2856ffb9ba2469f44c0587a7a75a8aa27c8cdf701eb167a6d08fd5a16"
RECALLS = (0.3, 0.5, 0.7, 0.9)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def eval_ids(eval_path: Path) -> set[str]:
    """Claim ids of the eval file; only the id field is kept."""
    lines = eval_path.read_text().splitlines()
    return {str(json.loads(ln)["id"]) for ln in lines if ln.strip()}


def refuse_eval(data: bytes, rows: Sequence[ClaimRow], eval_path: Path) -> None:
    """refuse_dev in reverse: the eval claims must never be scored here."""
    digest = sha256(data)
    if digest == FROZEN_EVAL_SHA256 or digest == sha256(eval_path.read_bytes()):
        raise VerifierConfigError("refusing: this file is the eval claims file")
    shared = {r.id for r in rows} & eval_ids(eval_path)
    if shared:
        raise VerifierConfigError(f"refusing: {len(shared)} claim(s) belong to the eval set")


def require_dev(data: bytes, rows: Sequence[ClaimRow], cfg: VerifierConfig) -> None:
    """Only the exact dev file recorded at tuning time is accepted."""
    if sha256(data) != cfg.dev.sha256:
        raise VerifierConfigError("refusing: file sha256 differs from the recorded dev sha256")
    if sorted(r.id for r in rows) != sorted(cfg.dev.claim_ids):
        raise VerifierConfigError("refusing: claim ids differ from the recorded dev claim ids")


def precision_at_recall(y: Sequence[int], s: Sequence[float], recall: float) -> float:
    """Highest precision at any threshold whose recall is >= `recall` (interpolated)."""
    prec, rec, _ = precision_recall_curve(y, s)
    return float(np.max(prec[rec >= recall]))


def curve_metrics(y: Sequence[int], s: Sequence[float]) -> dict[str, float]:
    out = {
        "auc_roc": float(roc_auc_score(y, s)),
        "auc_pr_ap": float(average_precision_score(y, s)),
    }
    out.update({f"p@r{r}": precision_at_recall(y, s, r) for r in RECALLS})
    return out


def write_scores(out: Path, ids: Sequence[str], y: Sequence[int], e: Sequence[float],
                 k: Sequence[float]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "unsupported", "e", "k"])
        w.writerows(zip(ids, y, e, k, strict=True))


def format_metrics(name: str, m: dict[str, float]) -> str:
    return f"{name}: " + " ".join(f"{key}={val:.3f}" for key, val in m.items())


def diagnose(dev_path: Path, eval_path: Path, cfg: VerifierConfig,
             make_scorer: Callable[[], Scorer], out: Path) -> list[str]:
    """Guards run before the scorer (and so the model) is built."""
    data = dev_path.read_bytes()
    rows = read_claims(data)
    refuse_eval(data, rows, eval_path)
    require_dev(data, rows, cfg)
    kept = [r for r in rows if r.label != "skip"]
    scored = score_rows(rows, make_scorer(), cfg.window_words)
    y = [int(s.gold == "unsupported") for s in scored]
    e = [s.entail for s in scored]
    k = [s.contra for s in scored]
    write_scores(out, [r.id for r in kept], y, e, k)
    return [
        f"n={len(y)} unsupported={sum(y)} supported={len(y) - sum(y)} "
        f"skip={len(rows) - len(kept)} base_rate={sum(y) / len(y):.3f}",
        format_metrics("score 1-e", curve_metrics(y, [1.0 - v for v in e])),
        format_metrics("score k", curve_metrics(y, k)),
        f"wrote {out.name} ({len(y)} rows: id, unsupported, e, k)",
    ]


def run(dev_path: Path, eval_path: Path, thresholds: Path, make_scorer: Callable[[], Scorer],
        out: Path) -> int:
    before = sha256(thresholds.read_bytes())
    print(f"thresholds sha256 before={before}")
    cfg = load_config(thresholds, pinned_revision())
    lines = diagnose(dev_path, eval_path, cfg, make_scorer, out)
    after = sha256(thresholds.read_bytes())
    print(f"thresholds sha256 after={after}")
    if after != before:
        raise VerifierConfigError("thresholds file changed during the run")
    print("\n".join(lines))
    return 0


def build_scorer() -> Scorer:
    from legallens.adapters.nli_hf import HfNli
    from legallens.evaluation.verify import NLI_DIR

    return HfNli(NLI_DIR).score


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, default=DEV)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    try:
        return run(args.dev, EVAL, THRESHOLDS, build_scorer, args.out)
    except (VerifierConfigError, OSError) as exc:
        print(f"STOP: {exc}")
    except ValueError as exc:  # pydantic messages can echo row text; print the type only
        print(f"STOP: {type(exc).__name__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
