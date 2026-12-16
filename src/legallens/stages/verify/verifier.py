"""Claim verification: max entailment and contradiction over evidence windows, then decide."""

from collections.abc import Callable, Mapping
from typing import NamedTuple

from legallens.domain.errors import NLILabelError
from legallens.domain.models import Label
from legallens.stages.verify.thresholds import Thresholds
from legallens.stages.verify.windows import make_windows

Scorer = Callable[[str, str], Mapping[str, float]]


class Evidence(NamedTuple):
    entail: float
    contra: float
    n_windows: int


class VerifyResult(NamedTuple):
    label: Label
    entail: float
    contra: float
    n_windows: int


def decide(entail: float, contra: float, t: Thresholds) -> Label:
    """Order matters: a supported call wins even when contradiction is also high."""
    if entail >= t.t_high:
        return Label.SUPPORTED
    if contra >= t.t_contra or entail < t.t_low:
        return Label.UNSUPPORTED
    return Label.ABSTAIN


def score_evidence(claim: str, evidence: str, scorer: Scorer, window_words: int) -> Evidence:
    """Max entailment and max contradiction over the windows of `evidence`."""
    windows = make_windows(evidence, window_words)
    if not windows:
        raise ValueError("evidence has no text")
    entail = contra = 0.0
    for window in windows:
        probs = scorer(window, claim)
        try:
            entail, contra = max(entail, probs["entailment"]), max(contra, probs["contradiction"])
        except KeyError:
            raise NLILabelError("scorer must return entailment and contradiction") from None
    return Evidence(entail, contra, len(windows))


def verify_claim(
    claim: str, evidence: str, scorer: Scorer, thresholds: Thresholds, window_words: int
) -> VerifyResult:
    e = score_evidence(claim, evidence, scorer, window_words)
    return VerifyResult(decide(e.entail, e.contra, thresholds), *e)
