import json
import sys
from pathlib import Path

import pytest

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import THRESHOLDS
from tests.fixtures.cuad import load_script

sys.path.insert(0, str(ROOT / "scripts"))  # the script imports the diagnostics' constants
tune = load_script("tune_v2_threshold")


def write_csv(path: Path, rows: list[tuple[str, int, float]]) -> Path:
    lines = ["id,unsupported,p_supported"] + [f"{i},{u},{p}" for i, u, p in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def write_th(tmp_path: Path, ids: list[str], n_sup: int, n_uns: int) -> Path:
    body = json.loads(THRESHOLDS.read_text())
    body["dev"].update(claim_ids=ids, n_supported=n_sup, n_unsupported=n_uns, n_skip=1)
    th = tmp_path / "th.json"
    th.write_text(json.dumps(body))
    return th


ROWS = [("d1", 1, 0.1), ("d2", 1, 0.3), ("d3", 0, 0.6), ("d4", 0, 0.9)]


@pytest.fixture
def setup(tmp_path: Path) -> tuple[Path, Path, Path]:
    scores = write_csv(tmp_path / "s.csv", ROWS)
    th = write_th(tmp_path, ["d1", "d2", "d3", "d4", "d5"], 2, 2)
    return scores, th, tmp_path / "out.json"


def test_picks_max_f1_and_writes_once(setup: tuple[Path, Path, Path],
                                      capsys: pytest.CaptureFixture[str]) -> None:
    scores, th, out = setup
    assert tune.run(scores, th, out) == 0
    rec = json.loads(out.read_text())
    assert rec["threshold"] == pytest.approx(0.7)  # 1 - 0.3: both unsupported, no supported
    assert rec["dev_metrics"]["f1_unsupported"] == 1.0
    assert rec["dev_metrics"]["confusion"]["supported"]["unsupported"] == 0
    assert rec["n"] == 4 and rec["model_revision"].startswith("96eafd01")
    assert "threshold=" in capsys.readouterr().out
    with pytest.raises(VerifierConfigError, match="chosen once"):
        tune.run(scores, th, out)


def test_tie_goes_to_higher_threshold() -> None:
    golds = ["unsupported", "supported", "unsupported", "supported"]
    # t=0.9 -> P=1/1, R=1/2, F1=0.667; t=0.4 -> P=2/3, R=1, F1=0.8; t=0.2 -> 0.667
    assert tune.pick_threshold(golds, [0.9, 0.6, 0.4, 0.2]) == 0.4
    # t=0.8 -> F1=1.0 beats t=0.1 -> F1=0.667
    assert tune.pick_threshold(["unsupported", "supported"], [0.8, 0.1]) == 0.8
    tied = ["unsupported", "supported", "supported", "unsupported"]
    # t=0.9: F1=0.667; t=0.3 (all four): P=0.5,R=1,F1=0.667 -> higher (0.9) wins
    assert tune.pick_threshold(tied, [0.9, 0.5, 0.4, 0.3]) == 0.9


@pytest.mark.parametrize("rows,msg", [
    (ROWS + [("e1", 0, 0.5)], "not recorded dev"),
    (ROWS + [("d1", 1, 0.1)], "duplicated"),
    (ROWS[:3], "counts differ"),
    ([("d1", 2, 0.1)] + ROWS[1:], "0 or 1"),
])
def test_refuses_non_dev_scores(setup: tuple[Path, Path, Path], rows: list[tuple[str, int, float]],
                                msg: str) -> None:
    scores, th, out = setup
    write_csv(scores, rows)
    with pytest.raises(VerifierConfigError, match=msg):
        tune.run(scores, th, out)
    assert not out.exists()


def test_refuses_eval_by_hash(setup: tuple[Path, Path, Path],
                              monkeypatch: pytest.MonkeyPatch) -> None:
    scores, th, out = setup
    monkeypatch.setattr(tune, "FROZEN_EVAL_SHA256", tune.sha256(scores.read_bytes()))
    with pytest.raises(VerifierConfigError, match="eval claims file"):
        tune.run(scores, th, out)
    assert not out.exists()
