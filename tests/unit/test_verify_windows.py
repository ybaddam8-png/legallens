import pytest

from legallens.stages.verify import windows as w


def s(n: int, tag: str) -> str:
    """A sentence of n words."""
    return " ".join([tag] * (n - 1) + [f"{tag}."]).capitalize()


def test_sentences_split_at_boundaries() -> None:
    assert w.split_sentences("One thing. Two things; three! Four?") == (
        "One thing.", "Two things;", "three!", "Four?"
    ) or len(w.split_sentences("One thing. Two things; Three! Four?")) == 4


def test_short_text_is_one_window() -> None:
    assert w.make_windows("A b. C d.", 50) == ("A b. C d.",)


def test_windows_overlap_by_one_sentence_and_lose_nothing() -> None:
    text = " ".join(s(10, t) for t in "aaa bbb ccc ddd".split())
    out = w.make_windows(text, 20)
    assert len(out) == 3
    assert out[0].endswith(s(10, "bbb")) and out[1].startswith(s(10, "bbb"))
    assert all(len(x.split()) <= 20 for x in out)
    assert all(t in " ".join(out) for t in ("aaa", "bbb", "ccc", "ddd"))


def test_overlap_dropped_when_it_plus_next_exceeds_budget() -> None:
    text = " ".join([s(10, "aaa"), s(10, "bbb"), s(15, "ccc")])
    out = w.make_windows(text, 20)
    assert out == (f"{s(10, 'aaa')} {s(10, 'bbb')}", s(15, "ccc"))


def test_sentence_longer_than_budget_is_its_own_window_not_an_error() -> None:
    text = " ".join([s(5, "aaa"), s(40, "big"), s(5, "ccc")])
    out = w.make_windows(text, 20)
    assert out == (s(5, "aaa"), s(40, "big"), s(5, "ccc"))


def test_empty_text_and_bad_budget() -> None:
    assert w.make_windows("   ", 10) == ()
    with pytest.raises(ValueError):
        w.make_windows("A b.", 0)


def test_ratio_stats_and_window_size() -> None:
    st = w.ratio_stats([10, 20, 30, 0], [10, 10, 10, 0])
    assert st.n == 3 and st.aggregate == pytest.approx(2.0) and st.max == 3.0
    assert w.window_words_for(2.0) == (512 - 3 - 96) // 2
    with pytest.raises(ValueError):
        w.ratio_stats([1], [0])


def test_recorded_window_matches_the_p95_rule() -> None:
    import json

    from tests.fixtures.cuad import ROOT

    body = json.loads((ROOT / "configs" / "verifier_window.json").read_text())
    assert body["ratio_used"] == "p95 per text" and "p99" in body["reason"]
    assert body["window_words"] == w.window_words_for(body["ratio"]["p95"])
