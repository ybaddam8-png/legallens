from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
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
    llm_model: str
    llm_fallback_model: str
    ollama_model: str
    ollama_base_url: str
    ollama_num_ctx: int = Field(gt=0)
    gemini_min_interval_s: float = Field(gt=0, allow_inf_nan=False)
    local_call_budget: int = Field(gt=0)
    max_calls_per_job: int = Field(gt=0)
    daily_call_budget: int = Field(gt=0)
    max_regenerations: int = Field(ge=0, le=2)
    cache_dir: Path
    regs_dir: Path
    regs_chunks_path: Path
    regs_max_tokens: int = Field(gt=0)
    regs_index_dir: Path
    retrieval_bm25_k: int = Field(gt=0)
    retrieval_dense_k: int = Field(gt=0)
    retrieval_rrf_k: int = Field(gt=0)
    retrieval_rerank_k: int = Field(gt=0)
    retrieval_final_k: int = Field(gt=0)
    retrieval_embed_batch_size: int = Field(gt=0)
    retrieval_index_headings: bool
    retrieval_eval_final_k: int = Field(gt=0)
    random_seed: int
    gemini_api_key: SecretStr = Field(default=SecretStr(""), validation_alias="GEMINI_API_KEY")

    @field_validator("llm_model", "llm_fallback_model", "ollama_model")
    @classmethod
    def _pinned(cls, name: str) -> str:
        """Aliases and preview models change under us and break cache reproducibility."""
        if name.endswith(("-latest", ":latest")) or any(w in name for w in ("preview", "exp")):
            raise ValueError(f"model must be a concrete release, not an alias or preview: {name}")
        return name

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
