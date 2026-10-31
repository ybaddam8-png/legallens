import hashlib
import json
import random
from pathlib import Path
from typing import Any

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


def _data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    rows = [{"text": f"t{i}", "labels": [i % 2, 1 - i % 2]} for i in range(4)]
    for name in ("train.jsonl", "val.jsonl"):
        (data / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (data / "categories.json").write_text('["a", "b"]')
    return data


def _fake_run(monkeypatch: pytest.MonkeyPatch) -> list[np.ndarray]:
    """Patch every network/torch seam; epoch 2 of 3 is the best by the progress signal."""
    perfect = np.array([[0.1, 0.9], [0.9, 0.1], [0.1, 0.9], [0.9, 0.1]], dtype=np.float32)
    per_epoch = [1 - perfect, perfect, np.full((4, 2), 0.6, dtype=np.float32)]
    supply = iter(per_epoch)
    y = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.float32)
    monkeypatch.setattr(train, "resolve_revision", lambda model: "abc123")
    monkeypatch.setattr(train, "build_state", lambda args, rev: {
        "args": args, "fp16": False, "val_x": [], "val_y": y, "model": None, "tokenizer": None,
    })
    losses = iter([0.9, 0.5, 0.6])
    monkeypatch.setattr(train, "train_epoch", lambda state, epoch: next(losses))
    monkeypatch.setattr(train, "predict", lambda *a: next(supply))
    return per_epoch


def _argv(tmp_path: Path) -> list[str]:
    return ["--model", "org/m", "--data-dir", str(tmp_path / "data"), "--out-dir",
            str(tmp_path / "out"), "--epochs", "3"]


def test_main_writes_epoch_files_best_probs_and_run_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _data_dir(tmp_path)
    assert not (data / "MANIFEST.txt").exists()
    per_epoch = _fake_run(monkeypatch)
    assert train.main(_argv(tmp_path)) == 0
    out = tmp_path / "out"
    for n, probs in enumerate(per_epoch, start=1):
        assert np.array_equal(np.load(out / f"val_probs_epoch{n}.npy"), probs)
    assert np.array_equal(np.load(out / "val_probs.npy"), per_epoch[1])
    run = json.loads((out / "run.json").read_text())
    want = {n: hashlib.sha256((data / n).read_bytes()).hexdigest() for n in train.DATA_FILES}
    assert run["data_sha256"] == want
    assert set(want) == {"train.jsonl", "val.jsonl", "categories.json"}
    assert run["revision"] == "abc123" and run["model"] == "org/m"
    assert run["reconstructed"] is False and run["best_epoch"] == 2
    assert [h["epoch"] for h in run["history"]] == [1, 2, 3]
    assert [h["train_loss"] for h in run["history"]] == [0.9, 0.5, 0.6]
    assert [h["val_micro_f1_at_0.5"] for h in run["history"]] == [0.0, 1.0, pytest.approx(2 / 3)]


@pytest.mark.parametrize("failing", ["write_run", "version"])
def test_probs_survive_a_failure_while_building_or_writing_run_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    _data_dir(tmp_path)
    per_epoch = _fake_run(monkeypatch)

    def boom(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(train, failing, boom)
    with pytest.raises(OSError):
        train.main(_argv(tmp_path))
    out = tmp_path / "out"
    assert np.array_equal(np.load(out / "val_probs.npy"), per_epoch[1])
    assert all((out / f"val_probs_epoch{n}.npy").exists() for n in (1, 2, 3))
    assert not (out / "run.json").exists()


def test_missing_data_file_fails_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _data_dir(tmp_path)
    (tmp_path / "data" / "categories.json").unlink()
    _fake_run(monkeypatch)
    monkeypatch.setattr(train, "build_state", lambda *a: pytest.fail("trained before hashing"))
    with pytest.raises(FileNotFoundError):
        train.main(_argv(tmp_path))


def test_seeds_run_before_model_init_and_the_shuffle_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    calls: list[str] = []
    real_rng = np.random.default_rng

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, *a: object, **k: object) -> "Tokenizer":
            return cls()

        def __call__(self, texts: list[str], **k: object) -> dict[str, list[list[int]]]:
            return {"input_ids": [[1, 2] for _ in texts]}

    class Model:
        @classmethod
        def from_pretrained(cls, *a: object, **k: object) -> Any:
            calls.append("model init")
            return torch.nn.Linear(2, 2)

    monkeypatch.setattr(transformers, "AutoTokenizer", Tokenizer)
    monkeypatch.setattr(transformers, "AutoModelForSequenceClassification", Model)
    monkeypatch.setattr(random, "seed", lambda s: calls.append(f"random.seed {s}"))
    monkeypatch.setattr(np.random, "seed", lambda s: calls.append(f"numpy.seed {s}"))
    monkeypatch.setattr(torch, "manual_seed", lambda s: calls.append(f"torch.seed {s}"))
    monkeypatch.setattr(np.random, "default_rng", lambda s: (calls.append("rng"), real_rng(s))[1])
    monkeypatch.setattr(train, "batches", lambda *a: (calls.append("batches"), iter([]))[1])
    args = train.parse_args(["--model", "m", "--data-dir", str(_data_dir(tmp_path)),
                             "--out-dir", str(tmp_path / "o"), "--no-fp16"])
    state = train.build_state(args, "rev")
    train.train_epoch(state, 1)
    assert calls == ["random.seed 42", "numpy.seed 42", "torch.seed 42", "model init", "rng",
                     "batches"]


def test_fp16_checkpoint_is_cast_to_float32_before_the_optimizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, *a: object, **k: object) -> "Tokenizer":
            return cls()

        def __call__(self, texts: list[str], **k: object) -> dict[str, list[list[int]]]:
            return {"input_ids": [[1, 2] for _ in texts]}

    class Model:
        @classmethod
        def from_pretrained(cls, *a: object, **k: object) -> Any:
            return torch.nn.Linear(2, 2).half()

    monkeypatch.setattr(transformers, "AutoTokenizer", Tokenizer)
    monkeypatch.setattr(transformers, "AutoModelForSequenceClassification", Model)
    args = train.parse_args(["--model", "m", "--data-dir", str(_data_dir(tmp_path)),
                             "--out-dir", str(tmp_path / "o"), "--no-fp16"])
    state = train.build_state(args, "rev")
    assert {p.dtype for p in state["model"].parameters()} == {torch.float32}
    optimizer_params = [p for g in state["optimizer"].param_groups for p in g["params"]]
    assert optimizer_params and {p.dtype for p in optimizer_params} == {torch.float32}


def test_script_stays_self_contained_and_short() -> None:
    source = Path(train.__file__).read_text()
    assert "import legallens" not in source and "from legallens" not in source
    assert len(source.splitlines()) <= 300


def test_trainer_never_reads_the_export_manifest() -> None:
    assert "MANIFEST" not in Path(train.__file__).read_text()
