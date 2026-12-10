from pathlib import Path

import faiss
import numpy as np
import pytest

from legallens.config.settings import Settings
from legallens.domain.errors import RegCorpusError
from legallens.domain.regs import RegChunk
from legallens.pipeline.retrieval import HybridRetriever, RetrievalLimits, RetrievalStack
from tests.fixtures.retrieval import FakeEmbedder, FakeLexical, FakeReranker, make_chunk

TEXTS = ["alpha one", "beta two", "gamma three", "delta four"]
# Query vector is (1, 0), so dense order is c1, c2, c3, c4.
VECTORS = [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]]


def _settings(**overrides: int) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None, regs_index_dir=Path("cache/regs"), **overrides
    )


def _index(vectors: list[list[float]]) -> faiss.Index:
    index = faiss.IndexFlatIP(len(vectors[0]))
    index.add(np.asarray(vectors, dtype=np.float32))
    return index


def _chunks() -> list[RegChunk]:
    return [make_chunk(f"c{i}", text=text) for i, text in enumerate(TEXTS, start=1)]


def _retriever(
    settings: Settings, lexical: FakeLexical, reranker: FakeReranker, index: faiss.Index
) -> HybridRetriever:
    stack = RetrievalStack(
        lexical=lexical,
        embedder=FakeEmbedder(),
        reranker=reranker,
        index=index,
        chunks=_chunks(),
    )
    return HybridRetriever(stack, RetrievalLimits.from_settings(settings))


def test_limits_come_from_config_yaml() -> None:
    limits = RetrievalLimits.from_settings(_settings())
    assert limits == RetrievalLimits(bm25_k=50, dense_k=50, rrf_k=60, rerank_k=20, final_k=5)


def test_pipeline_respects_configured_limits() -> None:
    settings = _settings(
        retrieval_bm25_k=2, retrieval_dense_k=3, retrieval_rerank_k=2, retrieval_final_k=2
    )
    lexical = FakeLexical({"q": [("c3", 5.0), ("c4", 4.0), ("c1", 1.0)]})
    reranker = FakeReranker({"gamma three": 0.2, "alpha one": 0.9})
    retriever = _retriever(settings, lexical, reranker, _index(VECTORS))
    results = retriever.retrieve("q")
    assert lexical.calls == [("q", 2)]
    # Fusion over [c3, c4] and [c1, c2, c3] gives c3, c1, c4, c2; rerank_k keeps two.
    assert reranker.passages == ["gamma three", "alpha one"]
    assert [(result.chunk_id, result.score) for result in results] == [
        ("c1", 0.9),
        ("c3", 0.2),
    ]


def test_dense_k_bounds_the_candidates_when_lexical_is_empty() -> None:
    settings = _settings(retrieval_dense_k=2, retrieval_rerank_k=20, retrieval_final_k=5)
    reranker = FakeReranker({"alpha one": 0.1, "beta two": 0.2})
    retriever = _retriever(settings, FakeLexical({"q": []}), reranker, _index(VECTORS))
    results = retriever.retrieve("q")
    assert reranker.passages == ["alpha one", "beta two"]
    assert [result.chunk_id for result in results] == ["c2", "c1"]


def test_embed_query_is_used_for_the_query_side() -> None:
    embedder = FakeEmbedder()
    stack = RetrievalStack(
        lexical=FakeLexical({"q": []}),
        embedder=embedder,
        reranker=FakeReranker({text: 0.0 for text in TEXTS}),
        index=_index(VECTORS),
        chunks=_chunks(),
    )
    HybridRetriever(stack, RetrievalLimits.from_settings(_settings())).retrieve("q")
    assert embedder.queries == ["q"] and embedder.embedded == []


def test_index_row_count_must_match_the_corpus() -> None:
    stack = RetrievalStack(
        lexical=FakeLexical(),
        embedder=FakeEmbedder(),
        reranker=FakeReranker({}),
        index=_index(VECTORS[:3]),
        chunks=_chunks(),
    )
    with pytest.raises(RegCorpusError, match="rebuild the index"):
        HybridRetriever(stack, RetrievalLimits.from_settings(_settings()))


def test_unknown_chunk_id_fails_loudly() -> None:
    settings = _settings(retrieval_dense_k=1, retrieval_rerank_k=2)
    reranker = FakeReranker({"alpha one": 0.1})
    retriever = _retriever(settings, FakeLexical({"q": [("zzz", 9.0)]}), reranker, _index(VECTORS))
    with pytest.raises(RegCorpusError, match="absent from the corpus"):
        retriever.retrieve("q")
