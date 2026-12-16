import pytest

from legallens.stages.summarize.summary import (
    build_prompt,
    check_copy,
    clean_summary,
    sentence_count,
)

CLAUSE = "Payment is due within thirty (30) days; the term is one (1) year and fees are 1,500."


def test_prompt_fills_one_slot_and_keeps_braces() -> None:
    assert build_prompt("A {clause} B", "x {y} z") == "A x {y} z B"
    for bad in ("no slot", "{clause} {clause}"):
        with pytest.raises(ValueError, match="exactly one"):
            build_prompt(bad, "t")


def test_clean_summary_collapses_whitespace_and_drops_label() -> None:
    assert clean_summary("  Summary:  Pays\n in   30 days. ") == "Pays in 30 days."
    assert clean_summary("   ") == ""


def test_sentence_count() -> None:
    assert sentence_count("") == 0
    assert sentence_count("One. Two. Three.") == 3
    assert sentence_count("Pays 1.5 percent. Done.") == 2


@pytest.mark.parametrize(
    "summary",
    [
        "Payment is due within 30 days.",
        "Payment is due within thirty days.",
        "The term is one year.",
        "The term is 1 year and fees are 1500.",
        "No numbers here at all.",
        "One party pays.",
    ],
)
def test_copied_numbers_and_durations_pass(summary: str) -> None:
    assert check_copy(CLAUSE, summary) == ()


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ("Payment is due within 45 days.", ("45", "45 day")),
        ("The term is two years.", ("2", "2 year")),
        ("Payment is due within 30 months.", ("30 month",)),
        ("Fees are 2,000.", ("2000",)),
    ],
)
def test_invented_numbers_and_durations_are_reported(
    summary: str, expected: tuple[str, ...]
) -> None:
    assert check_copy(CLAUSE, summary) == expected
