from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Precedence: init args > LEGALLENS_* env > .env > configs/default.yaml."""

    model_config = SettingsConfigDict(
        env_prefix="LEGALLENS_",
        env_file=ROOT / ".env",
        yaml_file=ROOT / "configs" / "default.yaml",
        extra="ignore",
    )

    llm_backend: Literal["gemini", "ollama"]
    max_calls_per_job: int = Field(gt=0)
    daily_call_budget: int = Field(gt=0)
    max_regenerations: int = Field(ge=0, le=2)
    cache_dir: Path
    gemini_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GEMINI_API_KEY")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml = YamlConfigSettingsSource(settings_cls)
        return (init_settings, env_settings, dotenv_settings, yaml)


def load_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # required fields come from configs/default.yaml
