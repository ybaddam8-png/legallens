import builtins
import json
from pathlib import Path
from types import ModuleType

import pytest

from legallens.config.prompts import load_prompt
from legallens.config.settings import Settings
from legallens.evaluation.gold_pool import freeze_pool, load_pool
from legallens.pipeline import claim_pool as cp
from legallens.pipeline.llm import build_local_budget, build_replay_llm
from tests.fixtures.claim_pool import FakeLLM, jobs, pool_row
from tests.fixtures.cuad import HAS_CUAD, ROOT, load_script

HAS_VAL = (ROOT / "data" / "processed" / "val.jsonl").exists()


@pytest.fixture(autouse=True)
def _scripts_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scripts import their siblings (make_cuad_split, prep_cuad) by bare name."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def _settings(tmp_path: Path) -> Settings:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    return s.model_copy(update={"cache_dir": tmp_path})


def test_manifest_notes_hold_the_pre_registered_rule_with_its_date() -> None:
    notes = " ".join(load_script("make_claims_pool_manifest").NOTES)
    for needle in ("2026-12-16", "before any label exists", "strictly in rank order",
                   "dev ranks 61-80", "source=mutation", "eval ranks 33-45", "fewer than 40",
                   "fewer than 200"):
        assert needle in notes


def test_settle_writes_once_and_refuses_a_different_rewrite(tmp_path: Path) -> None:
    m = load_script("make_claims_pool_manifest")
    path = tmp_path / "m.json"
    assert m.settle(path, "a\n") == "written"
    assert m.settle(path, "a\n") == "unchanged"
    with pytest.raises(SystemExit):
        m.settle(path, "b\n")


@pytest.mark.skipif(not (HAS_CUAD and HAS_VAL), reason="needs data/cuad and data/processed")
def test_manifest_is_deterministic_val_only_and_text_free() -> None:
    m = load_script("make_claims_pool_manifest")
    split, manifest = m.build()
    again_split, again = m.build()
    assert (m.render(split), m.render(manifest)) == (m.render(again_split), m.render(again))
    assert not set(split["dev"]) & set(split["eval"])
    assert abs(len(split["dev"]) - len(split["eval"])) <= 1
    assert {e["contract_id"] for e in manifest["dev"]} <= set(split["dev"])
    assert {e["contract_id"] for e in manifest["eval"]} <= set(split["eval"])
    assert (len(manifest["dev"]), len(manifest["eval"])) == (80, 45)
    assert all(e["rank"] == i for i, e in enumerate(manifest["dev"], 1))
    seeds = set(json.loads((ROOT / "data/splits/cuad_split.json").read_text())["seed_contracts"])
    assert not seeds & (set(split["dev"]) | set(split["eval"]))
    assert set(manifest["dev"][0]) == {
        "rank", "contract_id", "clause_id", "span", "clause_sha256", "words", "category"
    }
    assert manifest["verifier_split_sha256"]


def test_parsers_have_the_documented_flags() -> None:
    gen = load_script("generate_claim_pool").parser().parse_args([])
    assert (gen.phase, gen.limit_dev, gen.limit_eval) == ("all", 60, 32)
    pilot = load_script("generate_claim_pool").parser().parse_args(
        ["--phase", "all", "--limit-dev", "10", "--limit-eval", "0", "--peek", "5"]
    )
    assert (pilot.limit_dev, pilot.limit_eval, pilot.peek) == (10, 0, 5)
    lab = load_script("label_claims").parser().parse_args(["--annotator", "a"])
    assert (lab.split, lab.subset, lab.make_subset) == ("dev", None, None)


def test_peek_prints_summary_and_claims_but_never_clause_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gen = load_script("generate_claim_pool")
    rows = [pool_row("cl-a"), pool_row("cl-b", used_fallback=True), pool_row("cl-c")]
    result = tmp_path / "claim_pool.jsonl"
    result.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    monkeypatch.setattr(gen, "RESULT", result)
    assert gen.main(["--peek", "2"]) == 0
    out = capsys.readouterr().out
    assert "SECRET-SUMMARY" in out
    assert "CLAIM-TEXT-cl-a" in out
    assert "CLAIM-TEXT-cl-b" in out
    assert "[fallback]" in out
    assert "CLAIM-TEXT-cl-c" not in out
    assert "CLAUSE-TEXT" not in out
    assert out.count("SUMMARY [") == 1


def _gold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *modules: ModuleType) -> Path:
    gold = tmp_path / "gold"
    gold.mkdir()
    rows = [pool_row(f"cl-{i}", "dev" if i < 3 else "eval") for i in range(5)]
    freeze_pool(gold / "claim_pool.jsonl", gold / "claim_pool.sha256", rows)
    for module in modules:
        monkeypatch.setattr(module, "GOLD", gold)
    return gold


def test_label_script_labels_resumes_and_gold_status_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    label, status = load_script("label_claims"), load_script("gold_status")
    gold = _gold(tmp_path, monkeypatch, label, status)
    keys = iter(["u", "s", "q"])
    monkeypatch.setattr(builtins, "input", lambda _p: next(keys))
    assert label.main(["--annotator", "ann", "--split", "all"]) == 0
    first = capsys.readouterr().out
    assert "Judge the claim against the CLAUSE only" in first
    assert "SECRET" not in first
    saved = [json.loads(x) for x in (gold / "claims_labels_ann.jsonl").read_text().splitlines()]
    assert sorted(r["label"] for r in saved) == ["supported", "unsupported"]
    assert {r["pool_sha256"] for r in saved} == {load_pool(
        gold / "claim_pool.jsonl", gold / "claim_pool.sha256").sha256}
    keys = iter(["x", "q"])
    assert label.main(["--annotator", "ann", "--split", "all"]) == 0
    assert "3 left" in capsys.readouterr().out
    assert len((gold / "claims_labels_ann.jsonl").read_text().splitlines()) == 3
    assert status.main() == 0
    out = capsys.readouterr().out
    assert "skip=1" in out
    assert "CLAIM-TEXT" not in out
    assert "still needed for 40" in out


def test_tools_refuse_a_pool_that_no_longer_matches_its_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    label, status = load_script("label_claims"), load_script("gold_status")
    gold = _gold(tmp_path, monkeypatch, label, status)
    pool = gold / "claim_pool.jsonl"
    pool.write_text(pool.read_text().replace("CLAIM-TEXT", "EDITED"))
    assert label.main(["--annotator", "ann"]) == 1
    assert status.main() == 1
    assert capsys.readouterr().out.count("does not match recorded sha256") == 2


def test_annotator_name_is_validated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    label = load_script("label_claims")
    _gold(tmp_path, monkeypatch, label)
    assert label.main(["--annotator", "../evil"]) == 1
    assert label.main([]) == 1


def test_make_subset_writes_hash_once_and_subset_restricts_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    label = load_script("label_claims")
    gold = _gold(tmp_path, monkeypatch, label)
    monkeypatch.setattr(label, "SUBSET", gold / "kappa_subset_ids.json")
    assert label.main(["--make-subset", "2"]) == 0
    body = json.loads((gold / "kappa_subset_ids.json").read_text())
    assert len(body["claim_ids"]) == 2
    assert body["seed"] == 42
    assert (gold / "kappa_subset_ids.sha256").read_text().split()[0]
    assert label.main(["--make-subset", "2"]) == 1
    keys = iter(["s", "s", "s"])
    monkeypatch.setattr(builtins, "input", lambda _p: next(keys, "q"))
    capsys.readouterr()
    args = ["--annotator", "ann", "--split", "all", "--subset", str(gold / "kappa_subset_ids.json")]
    assert label.main(args) == 0
    labeled = (gold / "claims_labels_ann.jsonl").read_text().splitlines()
    assert {json.loads(x)["id"] for x in labeled} == set(body["claim_ids"])


def test_freeze_needs_both_phases_and_then_appends_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    gen = load_script("generate_claim_pool")
    gold = tmp_path / "gold"
    monkeypatch.setattr(gen, "GOLD", gold)
    settings = _settings(tmp_path)
    local = build_local_budget(settings)
    prov = cp.Provenance(settings.random_seed, settings.ollama_num_ctx)
    work = jobs(3)
    assert gen.freeze(work, settings, local, prov) == 1
    assert "INCOMPLETE" in capsys.readouterr().out
    assert not (gold / "claim_pool.jsonl").exists()
    live = FakeLLM(unique=True)
    replay = build_replay_llm(settings, local)
    from legallens.adapters.llm_cache import CachedLLM, LLMCache

    stack = CachedLLM(LLMCache(tmp_path / "llm"), local, live)
    s = cp.Step(stack, load_prompt("summarize_v1"), settings.ollama_model)
    d = cp.Step(stack, load_prompt("decompose_v1"), settings.llm_model)
    cp.run_rows(work[:2], s, d, prov)
    cp.run_summaries(work, s)
    assert gen.freeze(work[:2], settings, local, prov) == 0
    first = (gold / "claim_pool.sha256").read_text()
    assert len(first.splitlines()) == 1
    assert gen.freeze(work, settings, local, prov) == 1
    cp.run_rows(work, s, d, prov)
    assert gen.freeze(work, settings, local, prov) == 0
    assert len((gold / "claim_pool.sha256").read_text().splitlines()) == 2
    assert (gold / "claim_pool.sha256").read_text().startswith(first)
    assert replay is not None
