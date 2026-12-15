import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors, types

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.gemini_client import RETRY_SLEEP_S, GeminiClient, Pacer
from legallens.adapters.llm_cache import CachedLLM, LLMCache
from legallens.domain.errors import BudgetExceededError, LLMBackendError
from legallens.domain.models import LLMRequest

PRIMARY = "models/gemini-2.5-flash"
FALLBACK = "models/gemini-2.5-flash-lite"
GAP = 5.0


class FakeClock:
    """Monotonic clock whose sleep only advances time, so tests never really sleep."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


def _err(code: int) -> errors.APIError:
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "status": "S", "message": "m"}})


class FakeModels:
    """Stands in for genai.Client().models; each outcome is a text or an exception to raise."""

    def __init__(self, *outcomes: str | None | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[str] = []
        self.configs: list[types.GenerateContentConfig] = []
        self.times: list[float] = []
        self.clock = FakeClock()
        self.duration = 0.0

    def generate_content(
        self, *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> Any:
        self.calls.append(model)
        self.times.append(self.clock.t)
        self.clock.t += self.duration
        self.configs.append(config)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(text=out)


class Counter:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> None:
        self.n += 1


def _client(models: FakeModels, gap: float = 0.0) -> tuple[GeminiClient, Counter, list[float]]:
    charge = Counter()
    pacer = Pacer(gap, models.clock.now, models.clock.sleep)
    return GeminiClient(models, FALLBACK, charge, pacer), charge, models.clock.sleeps


def _run(models: FakeModels) -> tuple[GeminiClient, Counter, list[float]]:
    client, charge, sleeps = _client(models)
    client.generate(LLMRequest(prompt="p", model=PRIMARY))
    return client, charge, sleeps


def test_success_is_one_call_at_temperature_zero() -> None:
    models = FakeModels("ok")
    _, charge, _ = _run(models)
    assert models.calls == [PRIMARY] and charge.n == 0
    assert models.configs[0].temperature == 0


def test_quota_error_falls_back_once_and_charges_it() -> None:
    models = FakeModels(_err(429), "ok")
    client, charge, sleeps = _client(models)
    response = client.generate(LLMRequest(prompt="p", model=PRIMARY))
    assert models.calls == [PRIMARY, FALLBACK] and response.model == FALLBACK
    assert charge.n == 1 and sleeps == []


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_other_errors_never_fall_back(code: int) -> None:
    models = FakeModels(_err(code), "unused")
    with pytest.raises(LLMBackendError, match=str(code)):
        _run(models)
    assert models.calls == [PRIMARY]


def test_server_error_retries_primary_once() -> None:
    models = FakeModels(_err(503), "ok")
    _, charge, sleeps = _run(models)
    assert models.calls == [PRIMARY, PRIMARY] and charge.n == 1 and sleeps == [RETRY_SLEEP_S]


def test_server_errors_are_bounded_to_three_calls() -> None:
    models = FakeModels(*[_err(500)] * 10)
    client, charge, sleeps = _client(models)
    with pytest.raises(LLMBackendError) as info:
        client.generate(LLMRequest(prompt="p", model=PRIMARY))
    assert models.calls == [PRIMARY, PRIMARY, FALLBACK] and charge.n == 2
    assert sleeps == [RETRY_SLEEP_S] and info.value.__cause__ is None
    assert info.value.__suppress_context__


def test_empty_response_raises_without_fallback() -> None:
    models = FakeModels(None, "unused")
    with pytest.raises(LLMBackendError, match="empty"):
        _run(models)
    assert models.calls == [PRIMARY]


def _gaps(times: list[float]) -> list[float]:
    return [b - a for a, b in zip(times, times[1:], strict=False)]


def test_first_call_does_not_wait() -> None:
    models = FakeModels("ok")
    _, _, sleeps = _run(models)
    assert sleeps == [] and models.times == [1000.0]


def test_consecutive_calls_are_spaced_by_the_gap() -> None:
    models = FakeModels("a", "b")
    client, _, sleeps = _client(models, GAP)
    client.generate(LLMRequest(prompt="p1", model=PRIMARY))
    client.generate(LLMRequest(prompt="p2", model=PRIMARY))
    assert _gaps(models.times) == [GAP] and sleeps == [GAP]


def test_gap_is_enforced_across_retry_and_fallback() -> None:
    models = FakeModels(_err(503), _err(503), "ok")
    client, _, sleeps = _client(models, GAP)
    client.generate(LLMRequest(prompt="p", model=PRIMARY))
    assert models.calls == [PRIMARY, PRIMARY, FALLBACK]
    assert _gaps(models.times) == [GAP, GAP]
    assert sleeps == [RETRY_SLEEP_S, GAP - RETRY_SLEEP_S, GAP]


def test_gap_is_enforced_before_a_quota_fallback() -> None:
    models = FakeModels(_err(429), "ok")
    client, _, sleeps = _client(models, GAP)
    client.generate(LLMRequest(prompt="p", model=PRIMARY))
    assert _gaps(models.times) == [GAP] and sleeps == [GAP]


def test_gap_counts_from_the_start_of_the_previous_call() -> None:
    models = FakeModels("a", "b")
    models.duration = 3.0
    client, _, sleeps = _client(models, GAP)
    client.generate(LLMRequest(prompt="p1", model=PRIMARY))
    client.generate(LLMRequest(prompt="p2", model=PRIMARY))
    assert sleeps == [GAP - 3.0] and _gaps(models.times) == [GAP]


def test_no_wait_when_the_gap_has_already_passed() -> None:
    models = FakeModels("a", "b")
    client, _, sleeps = _client(models, GAP)
    client.generate(LLMRequest(prompt="p1", model=PRIMARY))
    models.clock.t += 10
    client.generate(LLMRequest(prompt="p2", model=PRIMARY))
    assert sleeps == []


def _cached(models: FakeModels, tmp_path: Path, max_job: int = 5) -> tuple[CachedLLM, BudgetGuard]:
    budget = BudgetGuard(max_job, 100, tmp_path / "b.sqlite")
    pacer = Pacer(GAP, models.clock.now, models.clock.sleep)
    client = GeminiClient(models, FALLBACK, budget.charge, pacer)
    return CachedLLM(LLMCache(tmp_path / "cache"), budget, client), budget


def test_cache_hit_never_waits_or_reaches_the_adapter(tmp_path: Path) -> None:
    models = FakeModels("a", "b")
    llm, budget = _cached(models, tmp_path)
    first = LLMRequest(prompt="p1", model=PRIMARY)
    llm.generate(first)
    assert llm.generate(first).text == "a"
    assert models.calls == [PRIMARY] and models.clock.sleeps == [] and models.clock.t == 1000.0
    assert budget.job_calls == 1
    llm.generate(LLMRequest(prompt="p2", model=PRIMARY))
    assert models.clock.sleeps == [GAP] and budget.job_calls == 2


def test_retry_and_fallback_are_charged_to_the_real_budget(tmp_path: Path) -> None:
    models = FakeModels(_err(503), _err(503), "ok")
    llm, budget = _cached(models, tmp_path)
    assert llm.generate(LLMRequest(prompt="p", model=PRIMARY)).model == FALLBACK
    assert models.calls == [PRIMARY, PRIMARY, FALLBACK] and budget.job_calls == 3
    with closing(sqlite3.connect(tmp_path / "b.sqlite")) as db:
        assert db.execute("SELECT n FROM calls").fetchall() == [(3,)]


def test_job_ceiling_stops_the_fallback_before_it_is_called(tmp_path: Path) -> None:
    models = FakeModels(_err(503), _err(503), "unused")
    llm, budget = _cached(models, tmp_path, max_job=2)
    with pytest.raises(BudgetExceededError):
        llm.generate(LLMRequest(prompt="p", model=PRIMARY))
    assert models.calls == [PRIMARY, PRIMARY] and budget.job_calls == 2
