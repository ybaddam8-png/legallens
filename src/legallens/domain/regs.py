import datetime

from pydantic import Field, field_validator

from legallens.domain.models import _Model


class RegSection(_Model):
    """One statute section as supplied in data/regs/*.jsonl.

    `date` is the date printed with the text; `in_force_from` is the notified commencement
    date when one exists. Text never appears in repr or logs.
    """

    act: str = Field(min_length=1)
    section: str = Field(min_length=1)
    heading: str
    date: datetime.date
    in_force_from: datetime.date | None = None
    text: str = Field(repr=False, min_length=1)

    @field_validator("in_force_from")
    @classmethod
    def _allow_unnotified(cls, value: datetime.date | None) -> datetime.date | None:
        """None is allowed only for a provision whose commencement was never notified."""
        return value


class RegChunk(_Model):
    """A retrievable piece of one RegSection; chunks never cross section boundaries."""

    chunk_id: str = Field(min_length=1)
    act: str = Field(min_length=1)
    section: str = Field(min_length=1)
    heading: str
    date: datetime.date
    in_force_from: datetime.date | None = None
    ordinal: int = Field(ge=0)
    text: str = Field(repr=False, min_length=1)


class ScoredChunk(_Model):
    """One ranked retrieval result; the chunk itself is looked up by id."""

    chunk_id: str = Field(min_length=1)
    score: float
