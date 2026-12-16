"""The tuned verifier thresholds file. No numeric defaults: without the file nothing runs."""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from legallens.domain.errors import VerifierConfigError


class _Rec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Thresholds(_Rec):
    t_high: float = Field(ge=0, le=1)
    t_low: float = Field(ge=0, le=1)
    t_contra: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> "Thresholds":
        if self.t_low > self.t_high:
            raise ValueError("t_low must not exceed t_high")
        return self


class DevRecord(_Rec):
    path: str
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    claim_ids: tuple[str, ...]
    n_supported: int = Field(ge=0)
    n_unsupported: int = Field(ge=0)
    n_skip: int = Field(ge=0)


class VerifierConfig(_Rec):
    thresholds: Thresholds
    target_recall: float
    target_met: bool
    rule: str
    window_words: int = Field(gt=0)
    model: str
    model_revision: str
    dev: DevRecord
    dev_metrics: dict[str, Any]


def load_config(path: Path, expected_revision: str) -> VerifierConfig:
    """Parse the thresholds file; refuse if it is absent, malformed or for another revision."""
    if not path.exists():
        raise VerifierConfigError(f"{path.name} is missing; run scripts/tune_verifier.py first")
    try:
        cfg = VerifierConfig.model_validate(json.loads(path.read_text()))
    except (ValueError, ValidationError) as exc:
        raise VerifierConfigError(f"{path.name} is invalid: {type(exc).__name__}") from None
    if cfg.model_revision != expected_revision:
        raise VerifierConfigError(f"{path.name} was tuned for a different model revision")
    return cfg
