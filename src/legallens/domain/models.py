from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1"
DISCLAIMER = "Guidance, not legal advice."


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Span(_Model):
    """[start, end) char offsets into the canonical normalized text."""

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "Span":
        if self.end < self.start:
            raise ValueError("end before start")
        return self


class NormalizedText(_Model):
    """Canonical text plus offsets[i] = index in the raw source of canonical char i."""

    text: str = Field(repr=False)
    offsets: tuple[int, ...] = Field(repr=False)

    @model_validator(mode="after")
    def _aligned(self) -> "NormalizedText":
        if len(self.offsets) != len(self.text):
            raise ValueError("offsets must align with text")
        return self

    def to_raw(self, span: Span) -> Span:
        """Map a canonical span to the raw span covering the same characters."""
        if span.end > len(self.text):
            raise ValueError("span outside text")
        if span.end == span.start:
            at = self.offsets[span.start] if span.start < len(self.text) else len(self.text)
            return Span(start=at, end=at)
        return Span(start=self.offsets[span.start], end=self.offsets[span.end - 1] + 1)


class Label(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    ABSTAIN = "abstain"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


# Text fields use repr=False so a stray log of a model never prints contract text.
class Clause(_Model):
    id: str
    span: Span
    text: str = Field(repr=False)
    clause_type: str | None = None


class Claim(_Model):
    id: str
    clause_id: str
    text: str = Field(repr=False)


class Verdict(_Model):
    claim_id: str
    label: Label
    score: float | None = None


class Finding(_Model):
    id: str
    clause_id: str
    kind: str
    claims: tuple[Claim, ...] = ()
    verdicts: tuple[Verdict, ...] = ()


class Job(_Model):
    id: str
    status: JobStatus
    contract_sha256: str


class AnalysisResult(_Model):
    schema_version: str = SCHEMA_VERSION
    disclaimer: str = DISCLAIMER
    job_id: str
    clauses: tuple[Clause, ...] = ()
    findings: tuple[Finding, ...] = ()


class LLMRequest(_Model):
    prompt: str = Field(repr=False)
    model: str
    params: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(_Model):
    text: str = Field(repr=False)
    model: str
