from datetime import date

import pytest
from pydantic import ValidationError

from legallens.domain.errors import RegParseError
from legallens.domain.regs import RegSection
from legallens.stages.corpus.parse import parse_reg_line
from tests.fixtures.regs import ACT, reg_line


def test_valid_line_parses() -> None:
    section = parse_reg_line(reg_line(), 3, source="a.jsonl")
    assert section.act == ACT and section.section == "12"
    assert section.date == date(2020, 1, 1)
    assert section.in_force_from == date(2020, 2, 1)


def test_null_in_force_from_is_allowed() -> None:
    section = parse_reg_line(reg_line(in_force_from=None), 1)
    assert section.in_force_from is None


def test_missing_field_names_the_field_and_line() -> None:
    row = reg_line()
    del row["section"]
    with pytest.raises(RegParseError) as exc:
        parse_reg_line(row, 7)
    message = str(exc.value)
    assert "'section' missing" in message and "line 7" in message


def test_extra_field_names_the_field_and_line() -> None:
    with pytest.raises(RegParseError) as exc:
        parse_reg_line(reg_line(source_url="https://example.test"), 4, source="b.jsonl")
    message = str(exc.value)
    assert "unknown field(s): source_url" in message
    assert "b.jsonl line 4" in message


def test_bad_date_is_rejected_without_echoing_the_value() -> None:
    with pytest.raises(RegParseError) as exc:
        parse_reg_line(reg_line(date="2020-13-40"), 9)
    message = str(exc.value)
    assert "'date'" in message and "line 9" in message
    assert "2020-13-40" not in message


def test_non_iso_force_date_is_rejected() -> None:
    with pytest.raises(RegParseError, match="in_force_from"):
        parse_reg_line(reg_line(in_force_from="1 Feb 2020"), 2)


def test_empty_text_is_rejected() -> None:
    with pytest.raises(RegParseError, match="'text'"):
        parse_reg_line(reg_line(text="   "), 5)


def test_error_never_echoes_section_text() -> None:
    marker = "SecretLoremMarker test sentence"
    row = reg_line(text=marker)
    del row["heading"]
    with pytest.raises(RegParseError) as exc:
        parse_reg_line(row, 6)
    assert marker not in str(exc.value)


def test_models_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        RegSection(**reg_line(), source_url="https://example.test")
