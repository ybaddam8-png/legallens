"""Tune verifier thresholds on the dev claims file; writes configs/verifier_thresholds.json."""

import hashlib
import json
from pathlib import Path

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import (
    NLI_NAME,
    ClaimRow,
    pinned_revision,
    read_claims,
    score_rows,
)
from legallens.stages.verify import metrics, tuning
from legallens.stages.verify.thresholds import DevRecord, Thresholds, VerifierConfig
from legallens.stages.verify.verifier import Scorer, decide

WINDOW = ROOT / "configs" / "verifier_window.json"


def read_window(path: Path, revision: str) -> int:
    if not path.exists():
        raise VerifierConfigError(f"{path.name} is missing; run scripts/measure_nli_window.py")
    body = json.loads(path.read_text())
    if body.get("model_revision") != revision:
        raise VerifierConfigError(f"{path.name} was measured for a different model revision")
    return int(body["window_words"])


def build_config(
    rows: list[ClaimRow], dev: tuple[Path, bytes], scorer: Scorer, revision: str, window: int
) -> VerifierConfig:
    path, data = dev
    scored = score_rows(rows, scorer, window)
    choice = tuning.tune(scored)
    t = Thresholds(t_high=choice.t_high, t_low=choice.t_low, t_contra=choice.t_contra)
    golds = [s.gold for s in scored]
    preds = [str(decide(s.entail, s.contra, t)) for s in scored]
    prf = metrics.unsupported_prf(golds, preds)
    shown = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
    return VerifierConfig(
        thresholds=t,
        target_recall=float(tuning.TARGET_RECALL),
        target_met=choice.target_met,
        rule=tuning.RULE,
        window_words=window,
        model=NLI_NAME,
        model_revision=revision,
        dev=DevRecord(
            path=str(shown),
            sha256=hashlib.sha256(data).hexdigest(),
            claim_ids=tuple(sorted(r.id for r in rows)),
            n_supported=golds.count("supported"),
            n_unsupported=golds.count("unsupported"),
            n_skip=len(rows) - len(scored),
        ),
        dev_metrics={
            "precision_unsupported": prf.precision,
            "recall_unsupported": prf.recall,
            "f1_unsupported": prf.f1,
            "accuracy": metrics.accuracy(golds, preds),
            "n_abstain": choice.n_abstain,
            "confusion": metrics.confusion(golds, preds),
        },
    )


def run_tune(dev_path: Path, out: Path) -> int:
    from legallens.adapters.nli_hf import HfNli
    from legallens.evaluation.verify import NLI_DIR

    if out.exists():
        raise VerifierConfigError(f"{out.name} exists; thresholds are tuned once. Delete to redo")
    revision = pinned_revision()
    window = read_window(WINDOW, revision)
    data = dev_path.read_bytes()
    cfg = build_config(read_claims(data), (dev_path, data), HfNli(NLI_DIR).score, revision, window)
    out.write_text(cfg.model_dump_json(indent=1) + "\n")
    d, m = cfg.dev, cfg.dev_metrics
    print(f"dev supported={d.n_supported} unsupported={d.n_unsupported} skip={d.n_skip}")
    print(f"t_high={cfg.thresholds.t_high} t_low={cfg.thresholds.t_low} "
          f"t_contra={cfg.thresholds.t_contra} target_met={cfg.target_met}")
    print(f"dev unsupported precision={m['precision_unsupported']:.3f} "
          f"recall={m['recall_unsupported']:.3f} abstain={m['n_abstain']}")
    if not cfg.target_met:
        print(f"NOTE: recall target {cfg.target_recall} was NOT met on dev")
    return 0
