from pathlib import Path

import pytest

from legallens.domain.errors import NLILabelError, VerifierConfigError
from legallens.domain.models import Label
from legallens.stages.verify.thresholds import Thresholds, load_config
from legallens.stages.verify.verifier import decide, verify_claim

T = Thresholds(t_high=0.8, t_low=0.2, t_contra=0.7)


@pytest.mark.parametrize(
    ("e", "k", "label"),
    [
        (0.8, 0.0, Label.SUPPORTED),
        (0.79, 0.69, Label.ABSTAIN),
        (0.5, 0.7, Label.UNSUPPORTED),
        (0.19, 0.0, Label.UNSUPPORTED),
        (0.2, 0.0, Label.ABSTAIN),
        (0.95, 0.99, Label.SUPPORTED),  # both high: supported wins by rule order
    ],
)
def test_decision_order(e: float, k: float, label: Label) -> None:
    assert decide(e, k, T) == label


def test_max_over_windows_uses_independent_maxima() -> None:
    probs = iter(
        [
            {"entailment": 0.9, "contradiction": 0.0},
            {"entailment": 0.1, "contradiction": 0.95},
        ]
    )
    text = "Alpha one two. Beta three four. Gamma five six."
    r = verify_claim("claim", text, lambda p, h: next(probs), T, 6)
    assert r.n_windows == 2 and r.entail == 0.9 and r.contra == 0.95
    assert r.label == Label.SUPPORTED


def test_scorer_without_required_labels_fails() -> None:
    with pytest.raises(NLILabelError):
        verify_claim("c", "Some text.", lambda p, h: {"neutral": 1.0}, T, 5)


def test_empty_evidence_fails() -> None:
    with pytest.raises(ValueError):
        verify_claim("c", " ", lambda p, h: {}, T, 5)


def test_thresholds_must_be_ordered() -> None:
    with pytest.raises(ValueError):
        Thresholds(t_high=0.3, t_low=0.5, t_contra=0.5)


def test_missing_or_invalid_thresholds_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(VerifierConfigError, match="missing"):
        load_config(tmp_path / "t.json", "rev")
    bad = tmp_path / "bad.json"
    bad.write_text('{"thresholds": {"t_high": 2}}')
    with pytest.raises(VerifierConfigError, match="invalid"):
        load_config(bad, "rev")
