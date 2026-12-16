"""Verifier evaluation on a gold claims file. Prints counts and metrics only, never text."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.stages.verify import metrics
from legallens.stages.verify.thresholds import VerifierConfig, load_config
from legallens.stages.verify.tuning import Scored
from legallens.stages.verify.verifier import Scorer, decide, score_evidence

THRESHOLDS = ROOT / "configs" / "verifier_thresholds.json"
LOCK = ROOT / "configs" / "models.lock.yaml"
NLI_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_DIR = ROOT / "models" / "deberta-v3-base-mnli-fever-anli"


class ClaimRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    clause_text: str = Field(repr=False)
    claim_text: str = Field(repr=False)
    label: Literal["supported", "unsupported", "skip"]


class Report(NamedTuple):
    n: int
    n_skip: int
    accuracy: float
    prf: metrics.Prf
    matrix: dict[str, dict[str, int]]
    n_abstain: int


def pinned_revision(lock: Path = LOCK) -> str:
    models = yaml.safe_load(lock.read_text())["models"]
    if NLI_NAME not in models:
        raise VerifierConfigError(f"{NLI_NAME} is not pinned in {lock.name}")
    return str(models[NLI_NAME])


def read_claims(data: bytes) -> list[ClaimRow]:
    return [ClaimRow.model_validate_json(ln) for ln in data.decode().splitlines() if ln.strip()]


def refuse_dev(data: bytes, rows: Sequence[ClaimRow], cfg: VerifierConfig) -> None:
    """The tuning claims must never be scored: same bytes, or any shared claim id."""
    if hashlib.sha256(data).hexdigest() == cfg.dev.sha256:
        raise VerifierConfigError("refusing: this file is the dev claims file used for tuning")
    shared = {r.id for r in rows} & set(cfg.dev.claim_ids)
    if shared:
        raise VerifierConfigError(f"refusing: {len(shared)} claim(s) belong to the dev tuning set")


def score_rows(rows: Sequence[ClaimRow], scorer: Scorer, window_words: int) -> list[Scored]:
    """(gold, max entailment, max contradiction) per non-skip claim; skips are never scored."""
    out = []
    for r in rows:
        if r.label != "skip":
            ev = score_evidence(r.claim_text, r.clause_text, scorer, window_words)
            out.append(Scored(r.label, ev.entail, ev.contra))
    return out


def evaluate(rows: Sequence[ClaimRow], scorer: Scorer, cfg: VerifierConfig) -> Report:
    scored = score_rows(rows, scorer, cfg.window_words)
    golds = [s.gold for s in scored]
    preds = [str(decide(s.entail, s.contra, cfg.thresholds)) for s in scored]
    return Report(
        len(scored),
        len(rows) - len(scored),
        metrics.accuracy(golds, preds),
        metrics.unsupported_prf(golds, preds),
        metrics.confusion(golds, preds),
        preds.count("abstain"),
    )


def format_report(r: Report) -> str:
    rate = r.n_abstain / r.n if r.n else 0.0
    lines = [
        f"n={r.n} skip={r.n_skip} abstain={r.n_abstain} abstain_rate={rate:.3f}",
        f"accuracy={r.accuracy:.3f} (abstain counts as wrong)",
        f"unsupported: precision={r.prf.precision:.3f} recall={r.prf.recall:.3f} "
        f"f1={r.prf.f1:.3f} (abstain is not an unsupported call)",
        "confusion (rows gold, cols predicted): " + " | ".join(metrics.PRED),
    ]
    lines += [f"  {g:12s} " + " ".join(f"{r.matrix[g][p]:5d}" for p in metrics.PRED)
              for g in metrics.GOLD]
    return "\n".join(lines)


def run_verify(claims: Path) -> int:
    from legallens.adapters.nli_hf import HfNli  # heavy import, only when a real run happens

    cfg = load_config(THRESHOLDS, pinned_revision())
    data = claims.read_bytes()
    rows = read_claims(data)
    refuse_dev(data, rows, cfg)
    print(format_report(evaluate(rows, HfNli(NLI_DIR).score, cfg)))
    return 0
