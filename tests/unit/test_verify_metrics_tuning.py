import pytest

from legallens.stages.verify import tuning
from legallens.stages.verify.metrics import (
    accuracy,
    cohen_kappa,
    confusion,
    unsupported_prf,
)
from legallens.stages.verify.tuning import Scored, tune


def test_grid_is_the_pre_registered_one() -> None:
    assert tuning.GRID[:4] == (0.01, 0.02, 0.05, 0.1)
    assert tuning.GRID[-4:] == (0.9, 0.95, 0.98, 0.99)
    assert len(tuning.GRID) == 23 and list(tuning.GRID) == sorted(tuning.GRID)


def test_abstain_is_a_recall_miss_and_not_a_positive_call() -> None:
    golds = ["unsupported", "unsupported", "supported", "supported"]
    preds = ["unsupported", "abstain", "unsupported", "supported"]
    p = unsupported_prf(golds, preds)
    assert (p.precision, p.recall) == (0.5, 0.5)
    assert accuracy(golds, preds) == 0.5
    row = confusion(golds, preds)["unsupported"]
    assert row == {"supported": 0, "unsupported": 1, "abstain": 1}


def test_prf_with_no_positive_calls_is_zero() -> None:
    assert unsupported_prf(["unsupported"], ["abstain"]) == (0.0, 0.0, 0.0)


def test_kappa_known_values_and_undefined_case() -> None:
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    with pytest.raises(ValueError):
        cohen_kappa(["a", "a"], ["a", "a"])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def _separable() -> list[Scored]:
    sup = [Scored("supported", 0.95, 0.01) for _ in range(5)]
    uns = [Scored("unsupported", 0.02, 0.9) for _ in range(5)]
    return sup + uns


def test_tuning_reaches_target_and_breaks_ties_to_the_highest_t_high() -> None:
    c = tune(_separable())
    assert c.target_met and c.precision == 1.0 and c.recall == 1.0
    assert c.t_high == 0.99  # every higher-precision tie goes to the stricter t_high


def test_tuning_unreachable_when_recall_needs_scores_the_grid_cannot_express() -> None:
    scored = [Scored("unsupported", 1.0, 0.0)] * 5 + [Scored("supported", 1.0, 0.0)]
    c = tune(scored)
    assert not c.target_met and c.recall == 0.0 and c.t_high == 0.99


def test_tuning_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        tune([Scored("supported", 0.9, 0.0)])
