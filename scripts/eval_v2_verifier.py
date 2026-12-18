"""V2 verifier (MiniCheck-Flan-T5-Large) on the eval claims, run ONCE (exploratory).

docs/v2_preregistration.md addendum 2: the pre-registered bar was not met; this is an exploratory
result. Requires configs/verifier_v2_thresholds.json with the recorded sha256, the frozen eval
file (sha256, 159 rows) and no dev overlap. Refuses if any results/verify_v2_eval.* exists.
After the guards pass it writes results/verify_v2_eval.lock before scoring; the lock is never
deleted here, so a crash after it still counts as the one run. Ids and numbers only.
"""

import argparse
import csv
import json
import os
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from diagnose_verifier_dev import EVAL, FROZEN_EVAL_SHA256, sha256
from diagnose_verifier_v2_dev import (
    MINICHECK_COMMIT,
    SupportScorer,
    build_scorer,
    require_minicheck_commit,
    require_punkt,
    require_snapshot,
)
from sklearn.metrics import roc_auc_score
from tune_v2_threshold import MODEL, pinned_revision_of, predict

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import (
    THRESHOLDS,
    ClaimRow,
    Report,
    bootstrap_ci,
    clause_key,
    format_report,
    pinned_revision,
    read_claims,
    refuse_dev,
)
from legallens.stages.verify import metrics
from legallens.stages.verify.thresholds import load_config

V2_THRESHOLDS = ROOT / "configs" / "verifier_v2_thresholds.json"
V2_THRESHOLDS_SHA256 = "119c094c89f789ca54512af9778aa2771563be3ca1b1022c5d27dc2288d6f06e"
EVAL_N = 159
STEM = "verify_v2_eval"
LABEL = ("EXPLORATORY: pre-registered bar (dev AUC-ROC >= 0.70) not met; "
         "see docs/v2_preregistration.md addendum 2")
V1_BLOCK = """V1 (DeBERTa-v3-base-mnli-fever-anli, ARCHITECTURE.md F8, results/verify_eval.md):
n=159 skip=0 abstain=0
  accuracy  0.522 [0.417, 0.627]
  precision 0.284 [0.190, 0.392]
  recall    0.658 [0.452, 0.846]
  f1        0.397 [0.276, 0.511]
  confusion supported: 58 supported, 63 unsupported | unsupported: 13 supported, 25 unsupported
  supported flagged as unsupported: 63 of 121
  AUC-ROC: not available (V1 per-claim eval scores were not saved; no new V1 scoring)"""


class Paths(NamedTuple):
    eval: Path
    v1_thresholds: Path
    v2_thresholds: Path
    out_dir: Path


def read_v2_threshold(path: Path) -> float:
    """The write-once V2 config: exact recorded bytes, same model revision and minicheck."""
    if not path.exists():
        raise VerifierConfigError(f"{path.name} is missing; run scripts/tune_v2_threshold.py")
    data = path.read_bytes()
    if sha256(data) != V2_THRESHOLDS_SHA256:
        raise VerifierConfigError(f"refusing: {path.name} sha256 differs from the recorded one")
    rec = json.loads(data)
    if rec["model_revision"] != pinned_revision_of(MODEL) or (
            rec["minicheck_commit"] != MINICHECK_COMMIT):
        raise VerifierConfigError("refusing: V2 config is for another model or minicheck")
    return float(rec["threshold"])


def read_eval(paths: Paths) -> list[ClaimRow]:
    data = paths.eval.read_bytes()
    if sha256(data) != FROZEN_EVAL_SHA256:
        raise VerifierConfigError("refusing: eval file sha256 differs from the frozen sha256")
    rows = read_claims(data)
    if len(rows) != EVAL_N:
        raise VerifierConfigError(f"refusing: eval file has {len(rows)} rows, not {EVAL_N}")
    refuse_dev(data, rows, load_config(paths.v1_thresholds, pinned_revision()))
    return rows


def guard(paths: Paths, preflight: Callable[[], None]) -> tuple[float, list[ClaimRow]]:
    """Every check that can fail without a model; nothing is written."""
    done = sorted(p.name for p in paths.out_dir.glob(f"{STEM}.*"))
    if done:
        raise VerifierConfigError(f"refusing: one run only; {', '.join(done)} exists")
    threshold = read_v2_threshold(paths.v2_thresholds)
    rows = read_eval(paths)
    preflight()
    return threshold, rows


def build_report(rows: Sequence[ClaimRow], p: Sequence[float], preds: Sequence[str]) -> Report:
    kept = [r for r in rows if r.label != "skip"]
    golds = [r.label for r in kept]
    keys = [clause_key(r.clause_text) for r in kept]
    return Report(len(kept), len(rows) - len(kept), metrics.accuracy(golds, preds),
                  metrics.unsupported_prf(golds, preds), metrics.confusion(golds, preds), 0,
                  len(set(keys)), bootstrap_ci(golds, preds, keys))


def format_v2(rep: Report, threshold: float, auc: float) -> str:
    flagged = rep.matrix["supported"]["unsupported"]
    n_sup = sum(rep.matrix["supported"].values())
    return "\n".join([
        LABEL, "",
        f"V2 ({MODEL}, revision {pinned_revision_of(MODEL)}, minicheck {MINICHECK_COMMIT}):",
        f"rule: unsupported iff 1 - p_supported >= {threshold!r} (dev max-F1, no abstain)",
        format_report(rep),
        f"supported flagged as unsupported: {flagged} of {n_sup}",
        f"AUC-ROC of 1 - p_supported: {auc:.3f} "
        "(supplementary, threshold-free, not pre-registered)",
        "", V1_BLOCK,
    ])


def write_outputs(out_dir: Path, rows: Sequence[ClaimRow], p: Sequence[float],
                  preds: Sequence[str], text: str) -> None:
    kept = [r for r in rows if r.label != "skip"]
    with (out_dir / f"{STEM}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "unsupported", "p_supported", "pred"])
        w.writerows((r.id, int(r.label == "unsupported"), v, pr)
                    for r, v, pr in zip(kept, p, preds, strict=True))
    (out_dir / f"{STEM}.md").write_text(text + "\n")


def run(paths: Paths, make_scorer: Callable[[], SupportScorer],
        preflight: Callable[[], None]) -> int:
    threshold, rows = guard(paths, preflight)
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    (paths.out_dir / f"{STEM}.lock").write_text(
        f"started {datetime.now(UTC).isoformat()} v2_thresholds_sha256={V2_THRESHOLDS_SHA256}\n")
    score = make_scorer()
    kept = [r for r in rows if r.label != "skip"]
    p = [score(r.clause_text, r.claim_text) for r in kept]
    s = [1.0 - v for v in p]
    preds = predict(s, threshold)
    auc = float(roc_auc_score([int(r.label == "unsupported") for r in kept], s))
    text = format_v2(build_report(rows, p, preds), threshold, auc)
    write_outputs(paths.out_dir, rows, p, preds, text)
    print(text)
    print(f"wrote {STEM}.md and {STEM}.csv; lock kept")
    return 0


def preflight_env() -> None:
    require_punkt()
    require_minicheck_commit()
    require_snapshot(MODEL)


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    argparse.ArgumentParser(description=__doc__).parse_args()
    paths = Paths(EVAL, THRESHOLDS, V2_THRESHOLDS, ROOT / "results")
    try:
        return run(paths, lambda: build_scorer("flan-t5-large"), preflight_env)
    except (VerifierConfigError, OSError, KeyError) as exc:
        print(f"STOP: {exc}")
    except Exception as exc:  # pydantic and model errors can echo row text; print the type only
        print(f"STOP: {type(exc).__name__}")
    if (paths.out_dir / f"{STEM}.lock").exists():
        print(f"STOP: {STEM}.lock exists and is kept; a re-run is the owner's decision")
    return 1


if __name__ == "__main__":
    sys.exit(main())
