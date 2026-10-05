import json

import pytest

from tests.fixtures.cuad import HAS_CUAD, MANIFEST, ROOT, load_manifest, split_script

REVISION = "d9c4ee0250ae2eb97bdb5b50773ab14ea62d0631"


def _ids() -> list[str]:
    kinds = ["alpha agreement"] * 60 + ["beta agreement"] * 40
    kinds += [f"gamma{i} agreement" for i in range(20)]
    return [f"C{n:03d}-EX-{kind}" for n, kind in enumerate(kinds)]


def test_two_runs_are_identical() -> None:
    s = split_script()
    ids, seeds = _ids(), _ids()[:2]
    assert s.render(s.build_manifest(ids, seeds, REVISION)) == s.render(
        s.build_manifest(list(reversed(ids)), seeds, REVISION)
    )


def test_no_id_in_two_splits_and_seeds_held_out() -> None:
    s = split_script()
    ids, seeds = _ids(), [_ids()[0], _ids()[70]]
    m = s.build_manifest(ids, seeds, REVISION)
    parts = [m["train"], m["val"], m["test"], m["seed_contracts"]]
    flat = [i for part in parts for i in part]
    assert len(flat) == len(set(flat)) == len(ids)
    assert m["seed_contracts"] == sorted(seeds)
    assert (len(m["train"]), len(m["val"]), len(m["test"])) == (94, 12, 12)


def test_unknown_seed_contract_is_rejected() -> None:
    with pytest.raises(ValueError):
        split_script().build_manifest(_ids(), ["nope"], REVISION)


def test_committed_manifest_is_disjoint_and_consistent() -> None:
    m = load_manifest()
    names = ("train", "val", "test", "seed_contracts")
    flat = [i for k in names for i in m[k]]
    assert len(flat) == len(set(flat))
    assert m["counts"] == {
        "train": len(m["train"]),
        "val": len(m["val"]),
        "test": len(m["test"]),
        "seed": len(m["seed_contracts"]),
    }
    assert str(m["revision"]).startswith("d9c4ee0") and isinstance(m["rng_seed"], int)
    claims = (ROOT / "data/gold/seed/claims.jsonl").read_text().splitlines()
    assert m["seed_contracts"] == sorted({json.loads(c)["contract_id"] for c in claims if c})


@pytest.mark.skipif(not HAS_CUAD, reason="data/cuad not downloaded")
def test_regeneration_matches_committed_manifest() -> None:
    s = split_script()
    fresh = s.build_manifest(s.read_titles(), s.load_seed_contracts(), s.cuad_dir().name)
    assert s.render(fresh) == MANIFEST.read_text()
