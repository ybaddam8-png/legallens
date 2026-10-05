from legallens.domain.models import Span
from legallens.stages.ingest.normalize import normalize_text


def test_whitespace_collapses_and_offsets_map_to_raw() -> None:
    raw = "  a  b\r\n\r\n\r\nc  "
    n = normalize_text(raw)
    assert n.text == "a b\n\nc"
    assert n.offsets == (2, 3, 5, 7, 7, 12)
    assert n.to_raw(Span(start=2, end=3)) == Span(start=5, end=6)


def test_nfkc_expansion_maps_each_char_to_its_source() -> None:
    n = normalize_text("ofﬁce")
    assert (n.text, n.offsets) == ("office", (0, 1, 2, 2, 3, 4))


def test_quotes_and_invisible_chars() -> None:
    n = normalize_text("“the­​ Term” — 5’s")
    assert n.text == '"the Term" - 5\'s'


def test_is_idempotent() -> None:
    once = normalize_text("A\t\tB \n\n\n\n C\x0cD").text
    assert normalize_text(once).text == once
