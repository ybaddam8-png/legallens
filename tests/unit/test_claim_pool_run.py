from pathlib import Path

import pytest

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.llm_cache import CachedLLM, LLMCache
from legallens.domain.errors import CacheMissError
from legallens.pipeline import claim_pool as cp
from tests.fixtures.claim_pool import FakeLLM, jobs, steps

PROV = cp.Provenance(42, 4096)


def _stack(tmp_path: Path, inner: FakeLLM | None, name: str = "b") -> CachedLLM:
    budget = BudgetGuard(1000, 1000, tmp_path / f"{name}.sqlite")
    return CachedLLM(LLMCache(tmp_path / "llm"), budget, inner)


def test_rows_carry_provenance_and_the_copy_check(tmp_path: Path) -> None:
    llm = _stack(tmp_path, FakeLLM(summary="The Licensee pays within 99 days."))
    s, d = steps(llm, llm)
    rows = cp.make_rows(jobs(1)[0], s, d, PROV)
    assert len(rows) == 2
    r = rows[0]
    assert (r.copy_check, r.copy_check_tokens) == ("fail", ("99", "99 day"))
    assert (r.summarizer_model, r.decomposer_model) == ("local-model", "remote-model")
    assert r.summarize_prompt_sha256 == s.prompt.sha256
    assert r.decompose_prompt_sha256 == d.prompt.sha256
    assert len(r.summarize_cache_key) == len(r.decompose_cache_key) == 64
    assert (r.ollama_seed, r.ollama_num_ctx, r.used_fallback) == (42, 4096, False)
    assert len({x.claim_id for x in rows}) == 2


def test_a_failed_copy_check_keeps_the_rows() -> None:
    inner = FakeLLM(summary="Pays in 99 days.")
    s, d = steps(inner, inner)
    assert len(cp.make_rows(jobs(1)[0], s, d, PROV)) == 2


def test_bad_claim_json_uses_the_sentence_fallback() -> None:
    inner = FakeLLM(summary="A pays. B pays.", claims="oops")
    s, d = steps(inner, inner)
    rows = cp.make_rows(jobs(1)[0], s, d, PROV)
    assert [r.claim_text for r in rows] == ["A pays.", "B pays."]
    assert all(r.used_fallback for r in rows)


def test_empty_summary_gives_no_rows_and_is_counted() -> None:
    inner = FakeLLM(summary="   ")
    s, d = steps(inner, inner)
    out = cp.run_rows(jobs(2), s, d, PROV)
    assert (out.rows, out.clauses_done, out.empty_summaries, out.stopped) == ([], 2, 2, None)


def test_crash_then_resume_makes_only_the_missing_live_calls(tmp_path: Path) -> None:
    work = jobs(5)
    first = FakeLLM(stop_after=3)
    s, _ = steps(_stack(tmp_path, first), None)
    done, stop = cp.run_summaries(work, s)
    assert (done, first.calls) == (3, 3)
    assert stop is not None
    assert "BudgetExceededError" in stop
    second = FakeLLM()
    s, _ = steps(_stack(tmp_path, second), None)
    assert cp.run_summaries(work, s) == (5, None)
    assert second.calls == 2


def test_budget_stop_in_phase_two_keeps_finished_clauses(tmp_path: Path) -> None:
    work = jobs(4)
    live = FakeLLM(unique=True)
    s, _ = steps(_stack(tmp_path, live), None)
    cp.run_summaries(work, s)
    replay = _stack(tmp_path, None)
    dec = FakeLLM(stop_after=2)
    _, d = steps(replay, _stack(tmp_path, dec, "g"))
    out = cp.run_rows(work, steps(replay, replay)[0], d, PROV)
    assert out.clauses_done == 2
    assert len(out.rows) == 4
    assert out.stopped is not None
    assert "BudgetExceededError" in out.stopped
    again = FakeLLM()
    _, d = steps(replay, _stack(tmp_path, again, "g"))
    final = cp.run_rows(work, steps(replay, replay)[0], d, PROV)
    assert (final.clauses_done, len(final.rows), final.stopped) == (4, 8, None)
    assert again.calls == 2


def test_replay_run_reports_a_missing_summary_without_calls(tmp_path: Path) -> None:
    replay = _stack(tmp_path, None)
    s, d = steps(replay, replay)
    out = cp.run_rows(jobs(2), s, d, PROV)
    assert out.rows == []
    assert out.stopped is not None
    assert "missing" in out.stopped
    with pytest.raises(CacheMissError):
        cp.make_rows(jobs(1)[0], s, d, PROV)


def test_dry_run_counts_live_calls_still_needed(tmp_path: Path) -> None:
    work = jobs(4)
    cache = LLMCache(tmp_path / "llm")
    s, d = steps(None, None)
    assert cp.dry_run(work, cache, s, d) == cp.DryRun(4, 0, 4)
    live = _stack(tmp_path, FakeLLM(unique=True))
    cp.run_summaries(work[:3], steps(live, None)[0])
    assert cp.dry_run(work, cache, s, d) == cp.DryRun(1, 3, 1)
    cp.run_rows(work[:2], *steps(live, live), PROV)
    assert cp.dry_run(work, cache, s, d) == cp.DryRun(1, 1, 1)


def test_cache_hits_charge_nothing(tmp_path: Path) -> None:
    llm = _stack(tmp_path, FakeLLM(unique=True))
    work = jobs(2)
    cp.run_rows(work, *steps(llm, llm), PROV)
    before = llm._budget.job_calls  # type: ignore[attr-defined]
    cp.run_rows(work, *steps(llm, llm), PROV)
    assert llm._budget.job_calls == before == 4  # type: ignore[attr-defined]
