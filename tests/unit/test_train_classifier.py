from pathlib import Path

import numpy as np
import pytest

from tests.fixtures.cuad import load_script

train = load_script("train_classifier")


def test_defaults_and_flags() -> None:
    a = train.parse_args(["--model", "m", "--data-dir", "d", "--out-dir", "o"])
    assert (a.max_len, a.epochs, a.lr, a.batch, a.grad_accum, a.seed) == (512, 5, 2e-5, 8, 4, 42)
    assert not a.no_fp16 and not a.save_weights
    b = train.parse_args(["--model", "m", "--data-dir", "d", "--out-dir", "o", "--no-fp16",
                          "--save-weights", "--max-len", "384"])
    assert b.no_fp16 and b.save_weights and b.max_len == 384 and b.data_dir == Path("d")


def test_model_is_required() -> None:
    with pytest.raises(SystemExit):
        train.parse_args(["--data-dir", "d", "--out-dir", "o"])


def test_pos_weight_is_negatives_over_positives_clipped_at_50() -> None:
    y = np.zeros((1000, 4), dtype=np.float32)
    y[:500, 0] = 1  # balanced -> 1
    y[:100, 1] = 1  # 900/100 -> 9
    y[:1, 2] = 1  # 999/1 -> clipped
    w = train.pos_weights(y)  # class 3 has no positives -> clipped, not infinite
    assert w.tolist() == [1.0, 9.0, 50.0, 50.0] and w.dtype == np.float32
    assert train.pos_weights(y, max_weight=5.0).max() == 5.0


def test_micro_f1_progress_signal() -> None:
    y = np.array([[1, 0], [0, 1]])
    assert train.micro_f1(y, np.array([[0.9, 0.1], [0.1, 0.9]])) == 1.0
    assert train.micro_f1(y, np.zeros((2, 2))) == 0.0


def test_manifest_hashes_parse(tmp_path: Path) -> None:
    lines = ["train.jsonl rows=3 sha256=abc", "val.jsonl rows=1 sha256=def"]
    (tmp_path / "MANIFEST.txt").write_text("\n".join(lines) + "\n")
    assert train.manifest_hashes(tmp_path) == {"train.jsonl": "abc", "val.jsonl": "def"}


def test_script_stays_self_contained_and_short() -> None:
    source = Path(train.__file__).read_text()
    assert "import legallens" not in source and "from legallens" not in source
    assert len(source.splitlines()) <= 300
