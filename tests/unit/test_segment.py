from legallens.domain.models import Clause
from legallens.stages.ingest.normalize import normalize_text
from legallens.stages.segment.segment import MAX_TOKENS, segment

BODY = "The Supplier shall deliver the goods to the Buyer within thirty days of each written order."


def _check(text: str, clauses: tuple[Clause, ...]) -> None:
    last = -1
    for c in clauses:
        assert c.text == text[c.span.start : c.span.end] and c.text == c.text.strip()
        assert len(c.text.split()) <= MAX_TOKENS
        assert c.span.start > last
        last = c.span.start
    covered = [False] * len(text)
    for c in clauses:
        covered[c.span.start : c.span.end] = [True] * (c.span.end - c.span.start)
    assert all(covered[i] for i, ch in enumerate(text) if not ch.isspace())


def test_numbered_clauses() -> None:
    text = f"1. Delivery. {BODY}\n2. Payment. {BODY}\n3.1 Term. {BODY}"
    cs = segment(text)
    _check(text, cs)
    assert [c.text[:3] for c in cs] == ["1. ", "2. ", "3.1"]


def test_lettered_items_split_after_colon_and_semicolon() -> None:
    text = f"The Buyer may terminate if:\n(a) {BODY[:-1]};\n(b) {BODY[:-1]};\n(c) {BODY}"
    cs = segment(text)
    _check(text, cs)
    assert [c.text[:3] for c in cs] == ["The", "(b)", "(c)"]
    assert "(a)" in cs[0].text  # the short lead-in joins its first item


def test_all_caps_heading_joins_following_body_not_the_clause_above() -> None:
    text = f"{BODY} {BODY}\n\nTERMINATION\n\n{BODY} {BODY}\n\nGOVERNING LAW\n\n{BODY} {BODY}"
    cs = segment(text)
    _check(text, cs)
    assert len(cs) == 3
    assert cs[1].text.startswith("TERMINATION") and cs[2].text.startswith("GOVERNING LAW")
    assert "TERMINATION" not in cs[0].text


def test_short_fragment_merges_into_previous_segment() -> None:
    text = f"1. Delivery. {BODY}\n\n2. Reserved.\n\n3. Payment. {BODY}"
    cs = segment(text)
    _check(text, cs)
    assert len(cs) == 2 and "2. Reserved." in cs[0].text


def test_short_first_fragment_joins_the_next_segment() -> None:
    text = f"EXHIBIT 10.1\n\n1. Delivery. {BODY}\n\n2. Payment. {BODY}"
    cs = segment(text)
    _check(text, cs)
    assert len(cs) == 2 and cs[0].text.startswith("EXHIBIT 10.1") and "1. Delivery" in cs[0].text


def test_no_structure_uses_overlapping_sentence_windows() -> None:
    text = " ".join([BODY] * 60)
    cs = segment(text)
    _check(text, cs)
    assert len(cs) >= 3
    assert all(a.span.end > b.span.start for a, b in zip(cs, cs[1:], strict=False))


def test_structured_long_segment_splits_at_sentences_without_overlap() -> None:
    text = f"1. Delivery. {BODY}\n\n2. Payment. " + " ".join([BODY] * 60)
    cs = segment(text)
    _check(text, cs)
    assert len(cs) >= 3 and cs[1].text.startswith("2. Payment.")
    assert all(a.span.end <= b.span.start for a, b in zip(cs[1:], cs[2:], strict=False))
    assert all(c.text.endswith(".") for c in cs)


def test_single_sentence_over_limit_is_hard_split_with_stride() -> None:
    text = " ".join(f"w{i}" for i in range(800)) + "."
    cs = segment(text)
    _check(text, cs)
    assert [len(c.text.split()) for c in cs] == [350, 350, 200]
    assert cs[1].text.split()[0] == "w300" and cs[2].text.split()[0] == "w600"


def test_hard_wrapped_indented_text_is_one_paragraph() -> None:
    wrapped = (
        "      1. Term. This Agreement shall continue for a period of\n"
        "      12 months from the Effective Date and thereafter until\n"
        "      Section 5 of this Agreement is satisfied, unless ended\n"
        "      earlier by either party on written notice.\n"
        "      2. Fees. The Buyer shall pay all undisputed invoices within\n"
        "      thirty days of receipt of each invoice from the Supplier."
    )
    n = normalize_text(wrapped)
    cs = segment(n.text)
    _check(n.text, cs)
    assert len(cs) == 2
    assert "12 months" in cs[0].text and "Section 5" in cs[0].text
    assert cs[1].text.startswith("2. Fees")


def test_empty_text_has_no_clauses() -> None:
    assert segment("") == ()
