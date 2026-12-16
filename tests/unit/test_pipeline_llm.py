from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import legallens.adapters.gemini_client as gemini_client
import legallens.pipeline.llm as pipeline_llm
from legallens.adapters.budget import BudgetGuard
from legallens.adapters.llm_cache import cache_key
from legallens.config.settings import Settings
from legallens.domain.errors import LLMBackendError
from legallens.domain.models import LLMRequest, LLMResponse
from legallens.obs.logging import configure_logging

SENTINEL = "sk-test-SENTINEL-7f3a"


class FakeGenai:
    """Replaces genai.Client: real construction is not proven network-free, so it is never run."""

    keys: list[str] = []

    def __init__(self, api_key: str, http_options: Any) -> None:
        FakeGenai.keys.append(api_key)
        self.models = SimpleNamespace(generate_content=self._fail)

    def _fail(self, **_: Any) -> Any:
        raise gemini_client.errors.ClientError(403, {"error": {"status": "PERMISSION_DENIED"}})


class CountingOllama:
    calls = 0

    def __init__(self, *_: Any) -> None:
        pass

    def generate(self, request: LLMRequest) -> LLMResponse:
        CountingOllama.calls += 1
        return LLMResponse(text="live", model=request.model)


def _settings(tmp_path: Path, backend: str, key: str = SENTINEL) -> Settings:
    s = Settings(_env_file=None, GEMINI_API_KEY=key)  # type: ignore[call-arg]
    return s.model_copy(update={"llm_backend": backend, "cache_dir": tmp_path})


def _budget(tmp_path: Path) -> BudgetGuard:
    return BudgetGuard(5, 100, tmp_path / "b.sqlite")


def test_gemini_key_never_appears_in_repr_errors_or_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging()
    monkeypatch.setattr(gemini_client.genai, "Client", FakeGenai)
    settings = _settings(tmp_path, "gemini")
    llm = pipeline_llm.build_llm(settings, _budget(tmp_path))
    with pytest.raises(LLMBackendError) as info:
        llm.generate(LLMRequest(prompt="p", model=pipeline_llm.active_model(settings)))
    assert FakeGenai.keys[-1] == SENTINEL
    shown = " ".join([repr(llm), str(llm), repr(settings), str(settings), str(info.value)])
    out = capsys.readouterr()
    assert SENTINEL not in shown + out.out + out.err
    assert '"backend": "gemini"' in out.err


def test_empty_gemini_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        pipeline_llm.build_llm(_settings(tmp_path, "gemini", key=""), _budget(tmp_path))


def test_cache_hit_makes_zero_inner_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline_llm, "OllamaClient", CountingOllama)
    settings = _settings(tmp_path, "ollama")
    request = LLMRequest(prompt="p", model=pipeline_llm.active_model(settings))
    assert request.model == "qwen2.5:3b"
    llm = pipeline_llm.build_llm(settings, _budget(tmp_path))
    llm.generate(request)
    before = CountingOllama.calls
    assert llm.generate(request).text == "live"
    assert CountingOllama.calls == before
    assert (tmp_path / "llm" / cache_key(request)[:2]).is_dir()


def test_gemini_min_interval_reaches_the_pacer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gemini_client.genai, "Client", FakeGenai)
    settings = _settings(tmp_path, "gemini").model_copy(update={"gemini_min_interval_s": 7.5})
    llm = pipeline_llm.build_llm(settings, _budget(tmp_path))
    assert llm._inner._pacer.min_interval_s == 7.5  # type: ignore[attr-defined]


def _rows(path: Path) -> list[tuple[str, int]]:
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(path)) as db:
        return list(db.execute("SELECT day, n FROM calls"))


def test_ollama_calls_use_only_the_local_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline_llm, "OllamaClient", CountingOllama)
    settings = _settings(tmp_path, "gemini")
    gemini = BudgetGuard(5, 100, tmp_path / "budget.sqlite")
    local = pipeline_llm.build_local_budget(settings)
    llm = pipeline_llm.build_local_llm(settings, local)
    llm.generate(LLMRequest(prompt="a", model=settings.ollama_model))
    llm.generate(LLMRequest(prompt="b", model=settings.ollama_model))
    assert (local.job_calls, gemini.job_calls) == (2, 0)
    assert _rows(tmp_path / "budget.sqlite") == []
    assert [n for _, n in _rows(tmp_path / "budget_local.sqlite")] == [2]
    assert local._max_job == local._max_day == settings.local_call_budget  # noqa: SLF001


def test_gemini_calls_use_only_the_gemini_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        pipeline_llm.GeminiClient, "from_key", staticmethod(lambda *_: CountingOllama())
    )
    settings = _settings(tmp_path, "ollama")
    gemini = BudgetGuard(5, 100, tmp_path / "budget.sqlite")
    local = pipeline_llm.build_local_budget(settings)
    pipeline_llm.build_gemini_llm(settings, gemini).generate(
        LLMRequest(prompt="c", model=settings.llm_model)
    )
    assert (gemini.job_calls, local.job_calls) == (1, 0)
    assert [n for _, n in _rows(tmp_path / "budget.sqlite")] == [1]
    assert _rows(tmp_path / "budget_local.sqlite") == []


def test_replay_llm_never_charges_and_misses_raise(tmp_path: Path) -> None:
    from legallens.domain.errors import CacheMissError

    settings = _settings(tmp_path, "gemini")
    budget = _budget(tmp_path)
    with pytest.raises(CacheMissError):
        pipeline_llm.build_replay_llm(settings, budget).generate(
            LLMRequest(prompt="never cached", model="m")
        )
    assert budget.job_calls == 0
