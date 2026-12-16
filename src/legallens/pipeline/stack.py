"""Load one verified index variant into a RetrievalStack (adapters are injected)."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import faiss

from legallens.adapters.bm25_index import BM25Index
from legallens.domain.ports import QueryEmbedder, Reranker
from legallens.domain.regs import RegChunk
from legallens.pipeline.index_build import BM25_FILE, INDEX_FILE, check_manifest
from legallens.pipeline.retrieval import RetrievalStack
from legallens.stages.retrieve.text import indexed_chunks


def load_stack(
    chunks: list[RegChunk],
    index_dir: Path,
    headings: bool,
    models: tuple[QueryEmbedder, Reranker],
    expected: Mapping[str, Any],
) -> RetrievalStack:
    """Refuses a stale index. Chunks in the stack carry the indexed text (heading + text or
    text only), so the reranker sees the same passage the indexes were built from."""
    check_manifest(index_dir, chunks, headings, expected)
    lexical = BM25Index()
    lexical.load(index_dir / BM25_FILE)
    return RetrievalStack(
        lexical=lexical,
        embedder=models[0],
        reranker=models[1],
        index=faiss.read_index(str(index_dir / INDEX_FILE)),
        chunks=indexed_chunks(chunks, headings),
    )
