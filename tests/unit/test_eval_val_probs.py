import csv
import json
from pathlib import Path

import numpy as np
import pytest

from legallens.stages.classify.thresholds import FIELDS
from tests.fixtures.cuad import ROOT, load_script


def _setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, np.ndarray]:
    module = load_script("eval_val_probs")
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    rng = np.random.default_rng(0)
    y = (rng.random((60, 41)) < 0.3).astype(int)
    y[:, 0] = 0
    y[:2, 0] = 1  # class 0: fewer than 5 positives, so it stays untuned
    for split in ("train", "val"):
        rows = [{"labels": row.tolist()} for row in y]
        (processed / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (processed / "categories.json").write_text(json.dumps([f"cat{i}" for i in range(41)]))
    monkeypatch.setattr(module, "PROCESSED", processed)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    probs = np.where(y == 1, 0.9, 0.1).astype(np.float32)
    np.save(tmp_path / "val_probs.npy", probs)
    return tmp_path, y


def test_synthetic_probs_write_the_baseline_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = _setup(tmp_path, monkeypatch)
    assert load_script("eval_val_probs").main([str(root / "val_probs.npy"), "--name", "synth"]) == 0
    with (root / "results" / "synth_val.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == FIELDS and len(rows) == 41 + 3
    assert rows[0]["tuned"] == "False" and rows[0]["threshold"] == "0.5"
    assert rows[1]["tuned"] == "True" and float(rows[1]["f1"]) == 1.0
    assert rows[-1]["category"] == "__micro__" and float(rows[-1]["f1"]) == 1.0


def test_all_epochs_prints_a_numerically_ordered_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, y = _setup(tmp_path, monkeypatch)
    perfect = np.where(y == 1, 0.9, 0.1).astype(np.float32)
    for n, probs in ((1, perfect), (2, 1 - perfect), (10, perfect)):
        np.save(root / f"val_probs_epoch{n}.npy", probs)
    module = load_script("eval_val_probs")
    assert module.main([str(root / "val_probs.npy"), "--name", "synth", "--all-epochs"]) == 0
    out = capsys.readouterr().out
    assert "learning-curve figure only" in out and "pre-registered best-by-progress" in out
    lines = [line for line in out.splitlines() if line.startswith("epoch ")]
    assert [line.split(":")[0] for line in lines] == ["epoch 1", "epoch 2", "epoch 10"]
    assert "macro-F1 1.000, micro-F1 1.000" in lines[0] and "micro-F1 1.000" not in lines[1]
    assert [f.name for f in (root / "results").iterdir()] == ["synth_val.csv"]


def test_all_epochs_off_by_default_and_shape_mismatch_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = _setup(tmp_path, monkeypatch)
    np.save(root / "val_probs_epoch1.npy", np.zeros((3, 41), dtype=np.float32))
    module = load_script("eval_val_probs")
    assert module.main([str(root / "val_probs.npy"), "--name", "synth"]) == 0
    assert "learning-curve" not in capsys.readouterr().out
    assert module.main([str(root / "val_probs.npy"), "--name", "synth", "--all-epochs"]) == 1


def test_wrong_shape_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = _setup(tmp_path, monkeypatch)
    np.save(root / "bad.npy", np.zeros((3, 41), dtype=np.float32))
    assert load_script("eval_val_probs").main([str(root / "bad.npy"), "--name", "bad"]) == 1


@pytest.mark.skipif(not (ROOT / "results" / "baseline_val.csv").exists(), reason="no baseline csv")
def test_header_matches_the_baseline_csv() -> None:
    header = (ROOT / "results" / "baseline_val.csv").read_text().splitlines()[0]
    assert header.split(",") == FIELDS
