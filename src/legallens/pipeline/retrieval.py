"""The only wiring point for hybrid retrieval.

BM25 top-N + dense top-N -> RRF (k) -> top-M -> cross-encoder rerank -> top-K.
All five numbers come from settings; stages/retrieve holds the pure math and adapters are
injected here. Chunk text moves between the corpus and the reranker but is never logged.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import faiss
import numpy as np
import structlog

from legallens.config.settings import Settings
from legallens.domain.errors import RegCorpusError
from legallens.domain.ports import LexicalIndex, QueryEmbedder, Reranker
from legallens.domain.regs import RegChunk, ScoredChunk
from legallens.stages.retrieve.fuse import reciprocal_rank_fusion
from legallens.stages.retrieve.hybrid import rank_ids, select_top

log = structlog.get_logger()

Arm = Literal["bm25_only", "dense_only", "hybrid", "hybrid_rerank"]


@dataclass(frozen=True)
class RetrievalLimits:
    """The five retrieval ceilings, all positive (validated by Settings)."""

    bm25_k: int
    dense_k: int
    rrf_k: int
    rerank_k: int
    final_k: int

    @classmethod
    def from_settings(cls, settings: Settings) -> "RetrievalLimits":
        return cls(
            bm25_k=settings.retrieval_bm25_k,
            dense_k=settings.retrieval_dense_k,
            rrf_k=settings.retrieval_rrf_k,
            rerank_k=settings.retrieval_rerank_k,
            final_k=settings.retrieval_final_k,
        )


@dataclass(frozen=True)
class RetrievalStack:
    """The injected pieces. `chunks` must be in FAISS row order: row i is chunks[i]."""

    lexical: LexicalIndex
    embedder: QueryEmbedder
    reranker: Reranker
    index: faiss.Index
    chunks: Sequence[RegChunk]


def _dense_hits(stack: RetrievalStack, query: str, k: int) -> list[tuple[str, float]]:
    """Inner-product search over normalised vectors, so scores are cosine similarities."""
    vector = np.asarray([stack.embedder.embed_query(query)], dtype=np.float32)
    scores, rows = stack.index.search(vector, k)
    hits = [
        (stack.chunks[row].chunk_id, float(score))
        for score, row in zip(scores[0], rows[0], strict=True)
        if row >= 0
    ]
    hits.sort(key=lambda hit: (-hit[1], hit[0]))
    return hits


class HybridRetriever:
    """Runs one query through lexical + dense retrieval, fusion and reranking."""

    def __init__(self, stack: RetrievalStack, limits: RetrievalLimits) -> None:
        if stack.index.ntotal != len(stack.chunks):
            raise RegCorpusError(
                f"index holds {stack.index.ntotal} rows but the corpus has "
                f"{len(stack.chunks)} chunks; rebuild the index"
            )
        self._stack = stack
        self._limits = limits
        self._chunks = {chunk.chunk_id: chunk for chunk in stack.chunks}

    def _passages(self, chunk_ids: Sequence[str]) -> list[str]:
        missing = [chunk_id for chunk_id in chunk_ids if chunk_id not in self._chunks]
        if missing:
            raise RegCorpusError(f"index returned chunks absent from the corpus: {missing[:3]}")
        return [self._chunks[chunk_id].text for chunk_id in chunk_ids]

    def _fused(self, query: str) -> list[tuple[str, float]]:
        limits, stack = self._limits, self._stack
        lexical = rank_ids(stack.lexical.search(query, limits.bm25_k), limits.bm25_k)
        dense = rank_ids(_dense_hits(stack, query, limits.dense_k), limits.dense_k)
        return reciprocal_rank_fusion([lexical, dense], limits.rrf_k)

    def retrieve(self, query: str) -> tuple[ScoredChunk, ...]:
        limits, stack = self._limits, self._stack
        fused = self._fused(query)[: limits.rerank_k]
        candidates = [chunk_id for chunk_id, _ in fused]
        scores = stack.reranker.rerank(query, self._passages(candidates))
        reranked = dict(zip(candidates, scores, strict=True))
        ranked = select_top(fused, reranked, limits.final_k)
        log.info("retrieval", candidates=len(candidates), results=len(ranked))
        return tuple(ScoredChunk(chunk_id=chunk_id, score=score) for chunk_id, score in ranked)

    def retrieve_arm(self, arm: Arm, query: str) -> tuple[ScoredChunk, ...]:
        """One evaluation arm. Without rerank the score is the arm's own (BM25, cosine, RRF)."""
        limits, stack = self._limits, self._stack
        if arm == "hybrid_rerank":
            return self.retrieve(query)
        if arm == "bm25_only":
            hits = stack.lexical.search(query, limits.bm25_k)
        elif arm == "dense_only":
            hits = _dense_hits(stack, query, limits.dense_k)
        else:
            hits = self._fused(query)
        return tuple(ScoredChunk(chunk_id=c, score=s) for c, s in hits[: limits.final_k])
