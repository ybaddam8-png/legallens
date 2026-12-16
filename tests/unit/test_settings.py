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


def test_models_are_pinned_to_concrete_names() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert (s.llm_model, s.llm_fallback_model) == (
        "models/gemini-2.5-flash",
        "models/gemini-2.5-flash-lite",
    )


@pytest.mark.parametrize(
    "name",
    ["models/gemini-flash-latest", "models/gemini-2.5-flash-preview-05-20", "gemini-exp-1206"],
)
def test_alias_and_preview_models_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("LEGALLENS_LLM_MODEL", name)
    with pytest.raises(ValueError, match="concrete release"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_ollama_latest_tag_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEGALLENS_OLLAMA_MODEL", "qwen2.5:latest")
    with pytest.raises(ValueError, match="concrete release"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_gemini_min_interval_defaults_to_five_seconds() -> None:
    assert Settings(_env_file=None).gemini_min_interval_s == 5.0  # type: ignore[call-arg]


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_gemini_min_interval_must_be_positive_and_finite(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("LEGALLENS_GEMINI_MIN_INTERVAL_S", value)
    with pytest.raises(ValueError, match="gemini_min_interval_s"):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_local_call_budget_default_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).local_call_budget == 5000  # type: ignore[call-arg]
    monkeypatch.setenv("LEGALLENS_LOCAL_CALL_BUDGET", "0")
    with pytest.raises(ValueError, match="local_call_budget"):
        Settings(_env_file=None)  # type: ignore[call-arg]
