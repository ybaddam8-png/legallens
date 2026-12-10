import pytest

from legallens.domain.regs import RegSection
from legallens.stages.corpus.chunk import chunk_section
from tests.fixtures.regs import LONG_TEXT, OVERSIZE_TEXT, SHORT_TEXT, reg_line


def _section(**overrides: object) -> RegSection:
    return RegSection(**reg_line(**overrides))


def test_short_section_is_one_chunk() -> None:
    chunks = chunk_section(_section(text=SHORT_TEXT))
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "test-act-s12-0" and chunks[0].ordinal == 0
    assert chunks[0].text == SHORT_TEXT


def test_long_section_splits_at_sentences_within_the_limit() -> None:
    chunks = chunk_section(_section(text=LONG_TEXT))
    assert len(chunks) > 1
    assert all(len(chunk.text.split()) <= 250 for chunk in chunks)
    assert all(chunk.text.endswith((".", "!", "?", ";")) for chunk in chunks)
    assert " ".join(chunk.text for chunk in chunks) == LONG_TEXT


def test_overlong_single_sentence_is_hard_split() -> None:
    chunks = chunk_section(_section(text=OVERSIZE_TEXT))
    assert [len(chunk.text.split()) for chunk in chunks] == [250, 250, 101]
    assert " ".join(chunk.text for chunk in chunks) == OVERSIZE_TEXT
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2]


def test_ids_are_stable_across_runs() -> None:
    section = _section(text=LONG_TEXT)
    assert chunk_section(section) == chunk_section(section)
    assert [chunk.chunk_id for chunk in chunk_section(section)] == [
        f"test-act-s12-{ordinal}" for ordinal in range(len(chunk_section(section)))
    ]


def test_max_tokens_is_applied_to_hard_windows() -> None:
    chunks = chunk_section(_section(text=OVERSIZE_TEXT), max_tokens=50)
    assert len(chunks) == 13
    assert all(len(chunk.text.split()) <= 50 for chunk in chunks)
    assert sum(len(chunk.text.split()) for chunk in chunks) == 601


def test_sections_never_merge() -> None:
    alpha = " ".join(f"Alpha sentence {i}." for i in range(120))
    beta = " ".join(f"Beta sentence {i}." for i in range(120))
    first = chunk_section(_section(section="1", text=alpha))
    second = chunk_section(_section(section="2", text=beta))
    assert all("Alpha" in chunk.text and "Beta" not in chunk.text for chunk in first)
    assert all("Beta" in chunk.text and "Alpha" not in chunk.text for chunk in second)
    assert {chunk.chunk_id.split("-s")[1].split("-")[0] for chunk in first} == {"1"}
    assert {chunk.chunk_id.split("-s")[1].split("-")[0] for chunk in second} == {"2"}


def test_non_positive_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive"):
        chunk_section(_section(), max_tokens=0)
