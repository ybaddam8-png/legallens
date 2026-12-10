from pathlib import Path

import pytest

from legallens.adapters.bm25_index import BM25Index, tokenize
from tests.fixtures.retrieval import make_chunk


def _index() -> BM25Index:
    index = BM25Index()
    index.add(
        [
            make_chunk("a1", text="alpha gamma"),
            make_chunk("b1", text="beta gamma"),
            make_chunk("c1", text="delta epsilon"),
        ]
    )
    return index


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Alpha, gamma! 42") == ["alpha", "gamma", "42"]


def test_search_returns_positive_hits_best_first() -> None:
    hits = _index().search("gamma", k=5)
    assert [chunk_id for chunk_id, _ in hits] == ["a1", "b1"]
    assert hits[0][1] == pytest.approx(hits[1][1])


def test_zero_idf_match_is_still_returned() -> None:
    index = BM25Index()
    index.add([make_chunk("a1", text="alpha"), make_chunk("b1", text="beta")])
    assert [chunk_id for chunk_id, _ in index.search("beta", k=5)] == ["b1"]


def test_search_drops_chunks_with_no_query_token() -> None:
    assert _index().search("omega", k=5) == []
    assert _index().search("", k=5) == []


def test_search_respects_k() -> None:
    assert len(_index().search("gamma", k=1)) == 1


def test_search_ranks_more_matching_tokens_first() -> None:
    # 11 chunks so the query terms have positive idf, as they would on a real corpus.
    index = BM25Index()
    chunks = [make_chunk("both", text="alpha gamma"), make_chunk("gamma", text="gamma")]
    chunks += [make_chunk(f"filler{i}", text=f"filler{i}") for i in range(9)]
    index.add(chunks)
    assert [chunk_id for chunk_id, _ in index.search("alpha gamma", k=5)] == ["both", "gamma"]


def test_search_on_empty_index_returns_nothing() -> None:
    assert BM25Index().search("gamma", k=5) == []


def test_search_requires_positive_k() -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        _index().search("gamma", 0)


def test_save_load_round_trip_preserves_ranking(tmp_path: Path) -> None:
    original = _index()
    path = tmp_path / "cache" / "bm25.pkl"
    original.save(path)
    assert path.is_file()
    restored = BM25Index()
    restored.load(path)
    assert restored.search("gamma", k=5) == original.search("gamma", k=5)


def test_add_appends_and_rebuilds(tmp_path: Path) -> None:
    index = BM25Index()
    index.add([make_chunk("a1", text="alpha")])
    index.add([make_chunk("b1", text="beta")])
    assert [chunk_id for chunk_id, _ in index.search("beta", k=5)] == ["b1"]
    path = tmp_path / "bm25.pkl"
    index.save(path)
    restored = BM25Index()
    restored.load(path)
    assert [chunk_id for chunk_id, _ in restored.search("alpha", k=5)] == ["a1"]
