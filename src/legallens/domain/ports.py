from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from legallens.domain.models import LLMRequest, LLMResponse
from legallens.domain.regs import RegChunk


class LLMClient(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse: ...


class NLIModel(Protocol):
    def score(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Probability per label name, labels read from the model's id2label."""
        ...


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class QueryEmbedder(Embedder, Protocol):
    """Embedder that can apply the model's query-only instruction prefix."""

    def embed_query(self, text: str) -> list[float]: ...


class LexicalIndex(Protocol):
    def add(self, chunks: Sequence[RegChunk]) -> None: ...

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """(chunk_id, score) pairs, best first, at most k."""
        ...


class Reranker(Protocol):
    def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...


class OCREngine(Protocol):
    def extract_text(self, pdf_path: Path) -> str: ...
