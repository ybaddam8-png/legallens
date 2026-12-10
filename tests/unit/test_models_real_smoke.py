"""Real-weight smoke tests: shapes only, never quality. Skipped when local weights are absent.

The models are loaded from models/ only; nothing is downloaded.
"""

from pathlib import Path

import pytest

from legallens.config.settings import ROOT

EMBED_DIR = ROOT / "models" / "bge-small-en-v1.5"
RERANK_DIR = ROOT / "models" / "bge-reranker-base"
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def has_weights(path: Path) -> bool:
    return any(
        (path / name).is_file() and (path / name).stat().st_size > 0 for name in WEIGHT_FILES
    )


needs_embedder = pytest.mark.skipif(
    not has_weights(EMBED_DIR), reason=f"no weights in {EMBED_DIR.name}"
)
needs_reranker = pytest.mark.skipif(
    not has_weights(RERANK_DIR), reason=f"no weights in {RERANK_DIR.name}"
)


@needs_embedder
def test_embedder_returns_normalised_vectors_and_a_query_vector() -> None:
    from legallens.adapters.embed_bge import BgeEmbedder

    embedder = BgeEmbedder(EMBED_DIR, batch_size=2)
    vectors = embedder.embed(["alpha beta", "gamma delta"])
    assert len(vectors) == 2
    assert len({len(vector) for vector in vectors}) == 1
    assert all(abs(sum(value * value for value in vector) - 1.0) < 1e-4 for vector in vectors)
    query = embedder.embed_query("test query")
    assert len(query) == len(vectors[0])


@needs_reranker
def test_reranker_returns_one_score_per_passage_in_order() -> None:
    from legallens.adapters.rerank_bge import BgeReranker

    reranker = BgeReranker(RERANK_DIR, batch_size=2)
    scores = reranker.rerank("test query", ["alpha beta", "gamma delta"])
    assert len(scores) == 2
    assert all(isinstance(score, float) for score in scores)
    assert reranker.rerank("test query", []) == []
