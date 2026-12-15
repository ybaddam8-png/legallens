from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors, types

from legallens.adapters.gemini_client import RETRY_SLEEP_S, GeminiClient
from legallens.domain.errors import LLMBackendError
from legallens.domain.models import LLMRequest

PRIMARY = "models/gemini-2.5-flash"
FALLBACK = "models/gemini-2.5-flash-lite"


def _err(code: int) -> errors.APIError:
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "status": "S", "message": "m"}})


class FakeModels:
    """Stands in for genai.Client().models; each outcome is a text or an exception to raise."""

    def __init__(self, *outcomes: str | None | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[str] = []
        self.configs: list[types.GenerateContentConfig] = []

    def generate_content(
        self, *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> Any:
        self.calls.append(model)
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


def _client(models: FakeModels) -> tuple[GeminiClient, Counter, list[float]]:
    charge, sleeps = Counter(), []
    return GeminiClient(models, FALLBACK, charge, sleeps.append), charge, sleeps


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
