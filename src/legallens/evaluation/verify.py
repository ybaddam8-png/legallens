"""Verifier evaluation on a gold claims file. Prints counts and metrics only, never text."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.retrieval_stats import HIGH, LOW, RESAMPLES, resample_indices
from legallens.stages.verify import metrics
from legallens.stages.verify.thresholds import VerifierConfig, load_config
from legallens.stages.verify.tuning import Scored
from legallens.stages.verify.verifier import Scorer, decide, score_evidence

THRESHOLDS = ROOT / "configs" / "verifier_thresholds.json"
LOCK = ROOT / "configs" / "models.lock.yaml"
NLI_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_DIR = ROOT / "models" / "deberta-v3-base-mnli-fever-anli"
BOOT_SEED = 42
METRICS = ("accuracy", "precision", "recall", "f1")


class ClaimRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    clause_text: str = Field(repr=False)
    claim_text: str = Field(repr=False)
    label: Literal["supported", "unsupported", "skip"]


class Ci(NamedTuple):
    low: float
    high: float
    n_undefined: int  # resamples dropped from this metric because it was undefined


class Report(NamedTuple):
    n: int
    n_skip: int
    accuracy: float
    prf: metrics.Prf
    matrix: dict[str, dict[str, int]]
    n_abstain: int
    n_clauses: int = 0
    ci: dict[str, Ci] | None = None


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


def clause_key(clause_text: str) -> str:
    """Same value as the pool's clause_sha256 (sha256 of the clause text)."""
    return hashlib.sha256(clause_text.encode()).hexdigest()


def bootstrap_ci(golds: Sequence[str], preds: Sequence[str], keys: Sequence[str]) -> dict[str, Ci]:
    """95% percentile CIs, resampling whole clauses (claims of one clause are correlated).
    Precision is undefined when a resample has no predicted unsupported, recall when it has no
    gold unsupported; those resamples are left out of that metric (and of F1) and counted."""
    clauses = sorted(set(keys))
    where = {k: i for i, k in enumerate(clauses)}
    cols = np.zeros((len(clauses), 4))  # correct, true positive, called, gold positive
    for g, p, k in zip(golds, preds, keys, strict=True):
        cols[where[k]] += (g == p, g == p == "unsupported", p == "unsupported", g == "unsupported")
    n = np.bincount([where[k] for k in keys], minlength=len(clauses))
    idx = resample_indices(len(clauses), BOOT_SEED)
    tot, size = cols[idx].sum(axis=1), n[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec, rec = tot[:, 1] / tot[:, 2], tot[:, 1] / tot[:, 3]
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    f1 = np.where(np.isnan(prec) | np.isnan(rec), np.nan, f1)
    series = {"accuracy": tot[:, 0] / size, "precision": prec, "recall": rec, "f1": f1}
    out = {}
    for name, vals in series.items():
        ok = vals[~np.isnan(vals)]
        lo, hi = (np.percentile(ok, [LOW, HIGH]) if len(ok) else (np.nan, np.nan))
        out[name] = Ci(float(lo), float(hi), int(np.isnan(vals).sum()))
    return out


def evaluate(rows: Sequence[ClaimRow], scorer: Scorer, cfg: VerifierConfig) -> Report:
    scored = score_rows(rows, scorer, cfg.window_words)
    golds = [s.gold for s in scored]
    preds = [str(decide(s.entail, s.contra, cfg.thresholds)) for s in scored]
    keys = [clause_key(r.clause_text) for r in rows if r.label != "skip"]
    return Report(
        len(scored),
        len(rows) - len(scored),
        metrics.accuracy(golds, preds),
        metrics.unsupported_prf(golds, preds),
        metrics.confusion(golds, preds),
        preds.count("abstain"),
        len(set(keys)),
        bootstrap_ci(golds, preds, keys) if scored else None,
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
    return "\n".join(lines + format_ci(r))


def format_ci(r: Report) -> list[str]:
    if r.ci is None:
        return []
    point = {"accuracy": r.accuracy, "precision": r.prf.precision, "recall": r.prf.recall,
             "f1": r.prf.f1}
    head = (f"95% percentile bootstrap CI: {RESAMPLES} resamples, seed {BOOT_SEED}, "
            f"resampled by clause ({r.n_clauses} clauses)")
    return [head] + [
        f"  {m:9s} {point[m]:.3f} [{r.ci[m].low:.3f}, {r.ci[m].high:.3f}] "
        f"undefined_resamples={r.ci[m].n_undefined}" for m in METRICS
    ]


def run_verify(claims: Path) -> int:
    from legallens.adapters.nli_hf import HfNli  # heavy import, only when a real run happens

    cfg = load_config(THRESHOLDS, pinned_revision())
    data = claims.read_bytes()
    rows = read_claims(data)
    refuse_dev(data, rows, cfg)
    print(format_report(evaluate(rows, HfNli(NLI_DIR).score, cfg)))
    return 0
