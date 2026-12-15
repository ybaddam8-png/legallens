from pathlib import Path

import pytest

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.llm_cache import CachedLLM, LLMCache, cache_key
from legallens.domain.errors import BudgetExceededError, CacheMissError
from legallens.domain.models import LLMRequest, LLMResponse
from legallens.obs.logging import configure_logging


class CountingLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text="out", model=request.model)


def _stack(tmp_path: Path, max_job: int = 5) -> tuple[CountingLLM, BudgetGuard, CachedLLM]:
    inner = CountingLLM()
    budget = BudgetGuard(max_job, 100, tmp_path / "b.sqlite")
    return inner, budget, CachedLLM(LLMCache(tmp_path / "llm"), budget, inner)


def test_miss_charges_once_then_hit_is_free(tmp_path: Path) -> None:
    inner, budget, llm = _stack(tmp_path)
    request = LLMRequest(prompt="p", model="m", params={"temperature": 0})
    assert llm.generate(request) == llm.generate(request)
    assert (inner.calls, budget.job_calls) == (1, 1)


def test_replay_miss_raises_and_charges_nothing(tmp_path: Path) -> None:
    budget = BudgetGuard(5, 100, tmp_path / "b.sqlite")
    replay = CachedLLM(LLMCache(tmp_path / "llm"), budget)
    with pytest.raises(CacheMissError):
        replay.generate(LLMRequest(prompt="p", model="m"))
    assert budget.job_calls == 0


def test_replay_serves_what_live_cached(tmp_path: Path) -> None:
    _, budget, live = _stack(tmp_path)
    request = LLMRequest(prompt="p", model="m")
    live.generate(request)
    replay = CachedLLM(LLMCache(tmp_path / "llm"), budget)
    assert replay.generate(request).text == "out"


def test_budget_halts_before_the_call(tmp_path: Path) -> None:
    inner, _, llm = _stack(tmp_path, max_job=1)
    llm.generate(LLMRequest(prompt="a", model="m"))
    with pytest.raises(BudgetExceededError):
        llm.generate(LLMRequest(prompt="b", model="m"))
    assert inner.calls == 1


def test_key_is_stable_and_param_sensitive() -> None:
    base = LLMRequest(prompt="p", model="m", params={"a": 1, "b": 2})
    same = LLMRequest(prompt="p", model="m", params={"b": 2, "a": 1})
    assert cache_key(base) == cache_key(same)
    assert cache_key(base) != cache_key(base.model_copy(update={"params": {"a": 1, "b": 3}}))
    assert cache_key(base) != cache_key(base.model_copy(update={"model": "other"}))


class FallbackLLM:
    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(text="secret answer", model="models/gemini-2.5-flash-lite")


def test_model_mismatch_logs_both_names_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging()
    budget = BudgetGuard(5, 100, tmp_path / "b.sqlite")
    llm = CachedLLM(LLMCache(tmp_path / "llm"), budget, FallbackLLM())
    request = LLMRequest(prompt="contract words", model="models/gemini-2.5-flash")
    llm.generate(request)
    llm.generate(request)
    err = capsys.readouterr().err
    assert err.count('"served": "models/gemini-2.5-flash-lite"') == 2
    assert '"requested": "models/gemini-2.5-flash"' in err
    assert "secret answer" not in err and "contract words" not in err
