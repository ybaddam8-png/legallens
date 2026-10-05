import hashlib
import json

import pytest

from legallens.config.settings import load_settings
from legallens.stages.classify.prep_cuad import downsample_zero
from tests.fixtures.cuad import ROOT, load_manifest

KAGGLE = ROOT / "data" / "kaggle"
PROCESSED = ROOT / "data" / "processed"

pytestmark = pytest.mark.skipif(
    not (KAGGLE / "MANIFEST.txt").exists(), reason="run scripts/export_kaggle_data.py"
)


def _rows(path):  # type: ignore[no-untyped-def]
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_manifest_counts_and_hashes_match_the_files() -> None:
    for line in (KAGGLE / "MANIFEST.txt").read_text().splitlines():
        name, rows, digest = line.split()
        assert digest == "sha256=" + hashlib.sha256((KAGGLE / name).read_bytes()).hexdigest()
        if name.endswith(".jsonl"):
            assert rows == f"rows={len(_rows(KAGGLE / name))}"


def test_only_train_and_val_contracts_are_exported() -> None:
    manifest = load_manifest()
    assert sorted(p.name for p in KAGGLE.glob("*.jsonl")) == ["train.jsonl", "val.jsonl"]
    allowed = {"train": set(manifest["train"]), "val": set(manifest["val"])}
    forbidden = set(manifest["test"]) | set(manifest["seed_contracts"])
    for split, ids in allowed.items():
        rows = _rows(KAGGLE / f"{split}.jsonl")
        assert {r["contract_id"] for r in rows} <= ids
        assert not {r["contract_id"] for r in rows} & forbidden
        assert all(len(r["labels"]) == 41 and r["text"] for r in rows)


def test_train_is_the_shared_downsample_and_val_is_natural() -> None:
    train = _rows(PROCESSED / "train.jsonl")
    kept = downsample_zero(train, load_settings().random_seed)
    key = lambda rows: [(r["contract_id"], r["clause_id"]) for r in rows]  # noqa: E731
    assert key(_rows(KAGGLE / "train.jsonl")) == key(kept)
    assert key(_rows(KAGGLE / "val.jsonl")) == key(_rows(PROCESSED / "val.jsonl"))
