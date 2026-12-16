import re
from typing import NamedTuple

from pydantic import TypeAdapter, ValidationError

MAX_CLAIM_TOKENS = 60
_FENCE_OPEN = re.compile(r"^```[A-Za-z]*\s*")
_FENCE_CLOSE = re.compile(r"\s*```$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'0-9])")
_STRINGS = TypeAdapter(list[str])


class ParsedClaims(NamedTuple):
    claims: tuple[str, ...]
    used_fallback: bool


def build_prompt(template: str, summary: str) -> str:
    if template.count("{summary}") != 1:
        raise ValueError("decompose template needs exactly one {summary} slot")
    return template.replace("{summary}", summary)


def split_sentences(text: str) -> tuple[str, ...]:
    """Rule-based fallback: one claim per sentence of the summary."""
    flat = " ".join(text.split())
    return tuple(s for s in _SENTENCE_END.split(flat) if s)


def _valid(items: list[str]) -> tuple[str, ...] | None:
    """Whitespace-normalized, de-duplicated; None if any item is empty or too long."""
    kept: list[str] = []
    for item in items:
        claim = " ".join(item.split())
        if not claim or len(claim.split()) > MAX_CLAIM_TOKENS:
            return None
        if claim not in kept:
            kept.append(claim)
    return tuple(kept) or None


def _json_list(raw: str) -> list[str] | None:
    body = _FENCE_CLOSE.sub("", _FENCE_OPEN.sub("", raw.strip()))
    start, end = body.find("["), body.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        return _STRINGS.validate_json(body[start : end + 1])
    except ValidationError:
        return None


def parse_claims(raw: str, summary: str) -> ParsedClaims:
    """Pydantic-validated JSON list of claims, else one claim per summary sentence."""
    items = _json_list(raw)
    valid = _valid(items) if items is not None else None
    if valid is not None:
        return ParsedClaims(valid, False)
    return ParsedClaims(split_sentences(summary), True)
