import pytest

from legallens.config.settings import Settings


def test_yaml_defaults_load() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (s.max_regenerations, s.llm_backend) == (2, "gemini")


def test_env_beats_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEGALLENS_MAX_CALLS_PER_JOB", "7")
    assert Settings(_env_file=None).max_calls_per_job == 7  # type: ignore[call-arg]


def test_api_key_is_never_printed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "sekret")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert "sekret" not in repr(s) and s.gemini_api_key.get_secret_value() == "sekret"
