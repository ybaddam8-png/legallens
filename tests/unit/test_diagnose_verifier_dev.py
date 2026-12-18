import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import THRESHOLDS
from tests.fixtures.cuad import load_script

diag = load_script("diagnose_verifier_dev")
SECRET = "Zebracorn indemnifies Quokka"


def claim(cid: str, label: str, good: bool) -> str:
    text = f"{SECRET} {'holds' if good else 'fails'}."
    return json.dumps({"id": cid, "clause_text": f"{SECRET} clause.", "claim_text": text,
                       "label": label})


def fake_scorer(premise: str, hypothesis: str) -> Mapping[str, float]:
    good = "holds" in hypothesis
    return {"entailment": 0.9 if good else 0.1, "contradiction": 0.1 if good else 0.8}


def write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path, Path]:
    dev = write(tmp_path / "dev.jsonl", [claim("d1", "supported", True),
                                         claim("d2", "unsupported", False),
                                         claim("d3", "supported", True),
                                         claim("d4", "unsupported", False),
                                         claim("d5", "skip", True)])
    ev = write(tmp_path / "eval.jsonl", [claim("e1", "supported", True)])
    body = json.loads(THRESHOLDS.read_text())
    body["dev"]["sha256"] = hashlib.sha256(dev.read_bytes()).hexdigest()
    body["dev"]["claim_ids"] = ["d1", "d2", "d3", "d4", "d5"]
    th = tmp_path / "th.json"
    th.write_text(json.dumps(body))
    return dev, ev, th


def test_run_scores_dev_and_never_prints_or_saves_text(
    files: tuple[Path, Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dev, ev, th = files
    out = tmp_path / "scores.csv"
    assert diag.run(dev, ev, th, lambda: fake_scorer, out) == 0
    shown = capsys.readouterr().out
    saved = out.read_text()
    assert "n=4 unsupported=2 supported=2 skip=1 base_rate=0.500" in shown
    assert "auc_roc=1.000" in shown and "p@r0.9=1.000" in shown
    assert saved.splitlines()[0] == "id,unsupported,e,k" and len(saved.splitlines()) == 5
    assert "Zebracorn" not in shown + saved
    assert shown.count(hashlib.sha256(th.read_bytes()).hexdigest()) == 2


def test_eval_file_is_refused_by_hash_before_the_scorer_is_built(
    files: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    _, ev, th = files

    def boom() -> object:
        raise AssertionError("scorer built")

    with pytest.raises(VerifierConfigError, match="eval claims file"):
        diag.run(ev, ev, th, boom, tmp_path / "o.csv")


def test_a_file_sharing_an_eval_id_is_refused(files: tuple[Path, Path, Path],
                                              tmp_path: Path) -> None:
    _, ev, th = files
    mixed = write(tmp_path / "mixed.jsonl", [claim("e1", "unsupported", False)])
    with pytest.raises(VerifierConfigError, match="1 claim"):
        diag.run(mixed, ev, th, lambda: fake_scorer, tmp_path / "o.csv")


def test_only_the_recorded_dev_file_is_accepted(files: tuple[Path, Path, Path],
                                                tmp_path: Path) -> None:
    dev, ev, th = files
    other = write(tmp_path / "other.jsonl", dev.read_text().splitlines()[:4])
    with pytest.raises(VerifierConfigError, match="recorded dev sha256"):
        diag.run(other, ev, th, lambda: fake_scorer, tmp_path / "o.csv")


def test_precision_at_recall_takes_the_best_threshold_meeting_the_recall() -> None:
    y, s = [1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]
    assert diag.precision_at_recall(y, s, 0.5) == 1.0
    assert diag.precision_at_recall(y, s, 0.9) == pytest.approx(2 / 3)
    m = diag.curve_metrics(y, s)
    assert m["auc_roc"] == pytest.approx(0.75)
