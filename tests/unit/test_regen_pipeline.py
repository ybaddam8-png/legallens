from pathlib import Path

import pytest

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.llm_cache import CachedLLM, LLMCache
from legallens.domain.errors import CacheMissError
from legallens.pipeline.regenerate import group_clauses, regenerate_clause, unlabeled_rows
from tests.fixtures.regen import CLAUSES, ScriptLLM, clause_rows, regen_steps, verdict


def stack(tmp_path: Path, inner: ScriptLLM | None) -> CachedLLM:
    guard = BudgetGuard(10, 10, tmp_path / "b.sqlite")
    return CachedLLM(LLMCache(tmp_path / "cache"), guard, inner)


def test_one_retry_makes_one_generate_and_one_decompose_call_and_records_provenance(
    tmp_path: Path,
) -> None:
    script = ScriptLLM(["fixed summary"], [["good a1", "good a4"]])
    rows = clause_rows("A", ["good a1", "bad a2"])
    out = regenerate_clause(rows, regen_steps(stack(tmp_path, script)), verdict, 2)
    assert len(script.prompts) == 2
    regen_prompt, dec_prompt = script.prompts
    assert CLAUSES["A"] in regen_prompt and "summary A" in regen_prompt
    assert "- bad a2" in regen_prompt
    assert CLAUSES["A"] not in dec_prompt and "fixed summary" in dec_prompt
    assert [r.claim_text for r in out.new_rows] == ["good a1", "good a4"]
    row = out.new_rows[0]
    assert row.clause_id == "cA#r1" and row.claim_id not in {r.claim_id for r in rows}
    assert row.summary_text == "fixed summary" and row.split == "eval"
    assert row.summarizer_model == "local-model" and row.decomposer_model == "remote-model"
    assert len(row.summarize_cache_key) == 64
    assert row.summarize_prompt_sha256 != row.decompose_prompt_sha256


def test_replay_reproduces_the_loop_from_the_cache_with_no_call(tmp_path: Path) -> None:
    script = ScriptLLM(["fixed summary"], [["good a4"]])
    rows = clause_rows("A", ["bad a2"])
    live = regenerate_clause(rows, regen_steps(stack(tmp_path, script)), verdict, 2)
    calls = len(script.prompts)
    replay = regenerate_clause(rows, regen_steps(stack(tmp_path, None)), verdict, 2)
    assert replay.result == live.result and replay.new_rows == live.new_rows
    assert len(script.prompts) == calls


def test_replay_with_an_empty_cache_fails_loudly(tmp_path: Path) -> None:
    with pytest.raises(CacheMissError):
        regenerate_clause(clause_rows("A", ["bad a2"]), regen_steps(stack(tmp_path, None)),
                          verdict, 2)


def test_clauses_with_no_unsupported_claim_make_no_call_and_no_rows(tmp_path: Path) -> None:
    script = ScriptLLM([], [])
    out = regenerate_clause(clause_rows("B", ["good b1", "unsure b2"]),
                            regen_steps(stack(tmp_path, script)), verdict, 2)
    assert script.prompts == [] and out.new_rows == []


def test_new_rows_are_only_the_displayed_claims_of_the_shown_round(tmp_path: Path) -> None:
    script = ScriptLLM(["s1"], [["good x", "bad y"]])
    out = regenerate_clause(clause_rows("A", ["bad a2"]), regen_steps(stack(tmp_path, script)),
                            verdict, 1)
    assert [r.claim_text for r in out.new_rows] == ["good x"] and out.result.partially_verified


def test_labeling_file_holds_only_claims_without_an_existing_label(tmp_path: Path) -> None:
    script = ScriptLLM(["s1"], [["good a1", "good a4", "good a4"]])
    rows = clause_rows("A", ["good a1", "bad a2"])
    out = regenerate_clause(rows, regen_steps(stack(tmp_path, script)), verdict, 1)
    fresh = unlabeled_rows(out.new_rows, rows)
    assert [r.claim_text for r in fresh] == ["good a4"]


def test_group_clauses_keeps_file_order_and_filters_the_split() -> None:
    rows = clause_rows("A", ["x", "y"]) + clause_rows("B", ["z"]) + clause_rows("A", ["d"], "dev")
    groups = group_clauses(rows, "eval")
    assert [[r.claim_text for r in g] for g in groups] == [["x", "y"], ["z"]]
