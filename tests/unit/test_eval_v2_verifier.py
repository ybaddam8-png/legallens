import json
import sys
from pathlib import Path
from typing import Any

import pytest

from legallens.config.settings import ROOT
from legallens.domain.errors import VerifierConfigError
from legallens.evaluation.verify import THRESHOLDS
from tests.fixtures.cuad import load_script

sys.path.insert(0, str(ROOT / "scripts"))  # the script imports the other scripts' guards
ev = load_script("eval_v2_verifier")
SECRET = "Zebracorn indemnifies Quokka"


def claim(cid: str, label: str, good: bool, clause: int) -> str:
    return json.dumps({"id": cid, "clause_text": f"{SECRET} clause {clause}.",
                       "claim_text": f"{SECRET} {'holds' if good else 'fails'}.", "label": label})


def fake_support(clause: str, claim_text: str) -> float:
    return 0.99 if "holds" in claim_text else 0.001  # unsupported score 0.01 vs 0.999


def boom() -> object:
    raise AssertionError("scorer built")


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    lines = [claim("e1", "supported", True, 1), claim("e2", "unsupported", False, 1),
             claim("e3", "supported", False, 2), claim("e4", "unsupported", False, 3)]
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text("\n".join(lines) + "\n")
    v1 = json.loads(THRESHOLDS.read_text())
    v1["dev"]["sha256"], v1["dev"]["claim_ids"] = "0" * 64, ["d1", "d2"]
    (tmp_path / "v1.json").write_text(json.dumps(v1))
    v2 = tmp_path / "v2.json"
    v2.write_text(ev.V2_THRESHOLDS.read_text())
    monkeypatch.setattr(ev, "FROZEN_EVAL_SHA256", ev.sha256(eval_path.read_bytes()))
    monkeypatch.setattr(ev, "EVAL_N", 4)
    monkeypatch.setattr(ev, "V2_THRESHOLDS_SHA256", ev.sha256(v2.read_bytes()))
    out = tmp_path / "results"
    out.mkdir()
    return ev.Paths(eval_path, tmp_path / "v1.json", v2, out)


def test_run_reports_metrics_and_never_prints_or_saves_text(
        paths: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert ev.run(paths, lambda: fake_support, lambda: None) == 0
    shown = capsys.readouterr().out
    out = paths.out_dir
    saved = (out / "verify_v2_eval.md").read_text() + (out / "verify_v2_eval.csv").read_text()
    assert ev.LABEL in shown and "V1 (DeBERTa" in shown
    assert "accuracy=0.750" in shown and "precision=0.667 recall=1.000" in shown
    assert "supported flagged as unsupported: 1 of 2" in shown
    assert "AUC-ROC of 1 - p_supported: 0.750 (supplementary" in shown
    assert "resampled by clause (3 clauses)" in shown
    assert (out / "verify_v2_eval.lock").exists()
    for text in (shown, saved):
        assert SECRET not in text and "holds" not in text


def test_refuses_second_run_and_keeps_lock(paths: Any) -> None:
    out = paths.out_dir
    (out / "verify_v2_eval.lock").write_text("started\n")
    with pytest.raises(VerifierConfigError, match="one run only"):
        ev.run(paths, boom, lambda: None)
    assert (out / "verify_v2_eval.lock").exists()


def test_crash_after_lock_keeps_lock(paths: Any) -> None:
    with pytest.raises(AssertionError):
        ev.run(paths, boom, lambda: None)
    assert (paths.out_dir / "verify_v2_eval.lock").exists()


@pytest.mark.parametrize("attr,value,msg", [
    ("V2_THRESHOLDS_SHA256", "0" * 64, "sha256 differs from the recorded"),
    ("FROZEN_EVAL_SHA256", "0" * 64, "differs from the frozen"),
    ("EVAL_N", 159, "not 159"),
])
def test_guards_fail_before_lock_and_scorer(paths: Any, monkeypatch: pytest.MonkeyPatch,
                                            attr: str, value: object, msg: str) -> None:
    monkeypatch.setattr(ev, attr, value)
    with pytest.raises(VerifierConfigError, match=msg):
        ev.run(paths, boom, lambda: None)
    assert not list(paths.out_dir.iterdir())


def test_refuses_dev_overlap(paths: Any) -> None:
    v1_path = paths.v1_thresholds
    v1 = json.loads(v1_path.read_text())
    v1["dev"]["claim_ids"] = ["e2"]
    v1_path.write_text(json.dumps(v1))
    with pytest.raises(VerifierConfigError, match="dev tuning set"):
        ev.run(paths, boom, lambda: None)
    assert not list(paths.out_dir.iterdir())


def test_preflight_failure_writes_no_lock(paths: Any) -> None:
    def fail() -> None:
        raise VerifierConfigError("refusing: minicheck commit unknown is not pinned")

    with pytest.raises(VerifierConfigError, match="not pinned"):
        ev.run(paths, boom, fail)
    assert not list(paths.out_dir.iterdir())


def test_missing_v2_config(paths: Any) -> None:
    paths.v2_thresholds.unlink()
    with pytest.raises(VerifierConfigError, match="missing"):
        ev.run(paths, boom, lambda: None)
