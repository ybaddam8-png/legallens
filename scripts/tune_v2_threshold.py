"""Pick the V2 verifier threshold on dev scores (docs/v2_preregistration.md, addendum 2).

Reads the dev scores written by diagnose_verifier_v2_dev.py (id, unsupported, p_supported); no
model, no network, and no claims file is opened. Refuses the input unless it is the dev set:
its sha256 must not be the frozen eval sha256, and its ids must be exactly the non-skip dev ids
recorded in configs/verifier_thresholds.json (a whitelist; the eval file is never read here).
Writes configs/verifier_v2_thresholds.json once; refuses to overwrite it.
"""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from diagnose_verifier_dev import FROZEN_EVAL_SHA256, sha256
from diagnose_verifier_v2_dev import MINICHECK_COMMIT, REPOS

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import LOCK, THRESHOLDS, pinned_revision
from legallens.stages.verify import metrics
from legallens.stages.verify.thresholds import DevRecord, load_config

MODEL = REPOS["flan-t5-large"]
SCORES = ROOT / "results" / "verifier_v2_dev_flan-t5-large.csv"
OUT = ROOT / "configs" / "verifier_v2_thresholds.json"
SCORE = "1 - p_supported"
RULE = ("predict unsupported iff 1 - p_supported >= threshold; threshold is the observed dev "
        "score that maximises dev F1 of unsupported; ties go to the higher threshold; no abstain")


def read_scores(data: bytes) -> tuple[list[str], list[int], list[float]]:
    rows = list(csv.DictReader(data.decode().splitlines()))
    if any(r["unsupported"] not in ("0", "1") for r in rows):
        raise VerifierConfigError("refusing: unsupported column must be 0 or 1")
    return ([r["id"] for r in rows], [int(r["unsupported"]) for r in rows],
            [1.0 - float(r["p_supported"]) for r in rows])


def require_dev_scores(data: bytes, ids: Sequence[str], y: Sequence[int], dev: DevRecord) -> None:
    """Refuse eval by hash; accept only the recorded non-skip dev ids (whitelist)."""
    if sha256(data) == FROZEN_EVAL_SHA256:
        raise VerifierConfigError("refusing: this file is the eval claims file")
    if len(set(ids)) != len(ids) or not set(ids) <= set(dev.claim_ids):
        raise VerifierConfigError("refusing: ids are duplicated or not recorded dev claim ids")
    if len(ids) != dev.n_supported + dev.n_unsupported or sum(y) != dev.n_unsupported:
        raise VerifierConfigError("refusing: counts differ from the recorded dev counts")


def predict(scores: Sequence[float], t: float) -> list[str]:
    return ["unsupported" if s >= t else "supported" for s in scores]


def pick_threshold(golds: Sequence[str], scores: Sequence[float]) -> float:
    """Max unsupported F1 over observed scores; ties go to the higher threshold."""
    def f1_then_t(t: float) -> tuple[float, float]:
        return metrics.unsupported_prf(golds, predict(scores, t)).f1, t

    return max(set(scores), key=f1_then_t)


def build_record(path: Path, data: bytes, dev: DevRecord) -> dict[str, object]:
    ids, y, scores = read_scores(data)
    require_dev_scores(data, ids, y, dev)
    golds = ["unsupported" if v else "supported" for v in y]
    t = pick_threshold(golds, scores)
    preds = predict(scores, t)
    prf = metrics.unsupported_prf(golds, preds)
    return {
        "rule": RULE, "score": SCORE, "threshold": t,
        "model": MODEL, "model_revision": pinned_revision_of(MODEL),
        "minicheck_commit": MINICHECK_COMMIT,
        "scores_csv": {"path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT)
                       else str(path), "sha256": sha256(data)},
        "dev_claims_sha256": dev.sha256,
        "n": len(y), "n_unsupported": sum(y),
        "dev_metrics": {"precision_unsupported": prf.precision, "recall_unsupported": prf.recall,
                        "f1_unsupported": prf.f1, "accuracy": metrics.accuracy(golds, preds),
                        "confusion": metrics.confusion(golds, preds)},
    }


def pinned_revision_of(repo: str, lock: Path = LOCK) -> str:
    rev = yaml.safe_load(lock.read_text())["models"].get(repo)
    if not rev:
        raise VerifierConfigError(f"{repo} is not pinned in {lock.name}")
    return str(rev)


def run(scores: Path, thresholds: Path, out: Path) -> int:
    if out.exists():
        raise VerifierConfigError(f"{out.name} exists; the V2 threshold is chosen once")
    dev = load_config(thresholds, pinned_revision()).dev
    rec = build_record(scores, scores.read_bytes(), dev)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    m = rec["dev_metrics"]
    assert isinstance(m, dict)
    print(f"n={rec['n']} unsupported={rec['n_unsupported']} threshold={rec['threshold']!r}")
    print(f"dev unsupported precision={m['precision_unsupported']:.3f} "
          f"recall={m['recall_unsupported']:.3f} f1={m['f1_unsupported']:.3f} "
          f"accuracy={m['accuracy']:.3f}")
    print("confusion (rows gold, cols predicted): supported | unsupported")
    for g in metrics.GOLD:
        row = m["confusion"][g]
        print(f"  {g:12s} {row['supported']:5d} {row['unsupported']:5d}")
    print(f"wrote {out.name} sha256={sha256(out.read_bytes())}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=SCORES)
    args = p.parse_args()
    try:
        return run(args.scores, THRESHOLDS, OUT)
    except (VerifierConfigError, OSError, KeyError) as exc:
        print(f"STOP: {exc}")
    except ValueError as exc:
        print(f"STOP: {type(exc).__name__}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
