import builtins
import json
from pathlib import Path

import pytest

from legallens.evaluation import run
from legallens.evaluation.gold_pool import freeze_pool
from tests.fixtures.claim_pool import pool_row
from tests.fixtures.cuad import load_script


def gold_with_two_pools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    label = load_script("label_claims")
    gold = tmp_path / "gold"
    gold.mkdir()
    freeze_pool(gold / "claim_pool.jsonl", gold / "claim_pool.sha256", [pool_row("cl-main")])
    freeze_pool(gold / "regen_pool.jsonl", gold / "regen_pool.sha256",
                [pool_row("cl-new1", "eval"), pool_row("cl-new2", "eval")])
    monkeypatch.setattr(label, "GOLD", gold)
    return gold


def test_pool_flag_defaults_to_the_frozen_pool_and_keeps_its_label_file_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label = load_script("label_claims")
    assert label.parser().parse_args(["--annotator", "a"]).pool == "claim_pool"
    gold = gold_with_two_pools(tmp_path, monkeypatch)
    keys = iter(["s", "q"])
    monkeypatch.setattr(builtins, "input", lambda _p: next(keys))
    assert label.main(["--annotator", "ann", "--split", "all"]) == 0
    assert (gold / "claims_labels_ann.jsonl").exists()
    assert not (gold / "regen_pool_labels_ann.jsonl").exists()


def test_a_second_pool_is_labeled_into_its_own_file_and_leaves_the_main_labels_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label = load_script("label_claims")
    gold = gold_with_two_pools(tmp_path, monkeypatch)
    main_labels = gold / "claims_labels_ann.jsonl"
    main_labels.write_text("")
    keys = iter(["u", "s", "q"])
    monkeypatch.setattr(builtins, "input", lambda _p: next(keys))
    args = ["--annotator", "ann", "--pool", "regen_pool", "--split", "eval"]
    assert label.main(args) == 0
    rows = [json.loads(x) for x in (gold / "regen_pool_labels_ann.jsonl").read_text().splitlines()]
    assert {r["pool_claim_id"] for r in rows} == {"cl-new1", "cl-new2"}
    assert main_labels.read_text() == ""


def test_pool_name_is_validated_and_make_subset_refuses_other_pools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label = load_script("label_claims")
    gold_with_two_pools(tmp_path, monkeypatch)
    assert label.main(["--annotator", "a", "--pool", "../x"]) == 1
    assert label.main(["--annotator", "a", "--pool", "regen_pool", "--make-subset", "1"]) == 1
    assert label.main(["--annotator", "a", "--pool", "missing"]) == 1


def test_regeneration_script_needs_exactly_one_mode() -> None:
    script = load_script("run_regeneration")
    assert script.parser().parse_args(["--dry-run"]).dry_run
    with pytest.raises(SystemExit):
        script.parser().parse_args([])
    with pytest.raises(SystemExit):
        script.parser().parse_args(["--live", "--freeze"])


def test_regen_suite_needs_replay_and_an_annotator() -> None:
    with pytest.raises(SystemExit):
        run.main(["--suite", "regen"])
    with pytest.raises(SystemExit):
        run.main(["--suite", "regen", "--replay"])
