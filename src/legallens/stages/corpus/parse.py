"""Strict parsing of one data/regs/*.jsonl line.

Errors name the field and line number and never echo the supplied text.
"""

from datetime import date

from pydantic import ValidationError

from legallens.domain.errors import RegParseError
from legallens.domain.regs import RegSection

_FIELDS = ("act", "section", "heading", "date", "in_force_from", "text")


def _error(line_no: int, source: str, message: str) -> RegParseError:
    where = f"{source} " if source else ""
    return RegParseError(f"{where}line {line_no}: {message}")


def _text(raw: dict[str, object], field: str, line_no: int, source: str) -> str:
    value = raw[field]
    if not isinstance(value, str):
        raise _error(line_no, source, f"field '{field}' must be a string")
    if not value.strip():
        raise _error(line_no, source, f"field '{field}' must not be empty")
    return value


def _date(value: object, field: str, line_no: int, source: str) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError:
            raise _error(
                line_no, source, f"field '{field}' is not an ISO date (YYYY-MM-DD)"
            ) from None
    raise _error(line_no, source, f"field '{field}' must be an ISO date string")


def _force_date(value: object, line_no: int, source: str) -> date | None:
    return None if value is None else _date(value, "in_force_from", line_no, source)


def parse_reg_line(raw: dict[str, object], line_no: int, source: str = "") -> RegSection:
    """Validate one already-decoded JSON object; `source` is the file name for messages."""
    for field in _FIELDS:
        if field not in raw:
            raise _error(line_no, source, f"field '{field}' missing")
    extra = sorted(set(raw) - set(_FIELDS))
    if extra:
        raise _error(line_no, source, f"unknown field(s): {', '.join(extra)}")
    try:
        return RegSection(
            act=_text(raw, "act", line_no, source),
            section=_text(raw, "section", line_no, source),
            heading=_text(raw, "heading", line_no, source),
            date=_date(raw["date"], "date", line_no, source),
            in_force_from=_force_date(raw["in_force_from"], line_no, source),
            text=_text(raw, "text", line_no, source),
        )
    except ValidationError as exc:
        loc = exc.errors()[0].get("loc", ())
        field = ".".join(str(part) for part in loc) or "record"
        raise _error(line_no, source, f"invalid value for field '{field}'") from None
