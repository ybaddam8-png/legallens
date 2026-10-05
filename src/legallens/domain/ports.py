from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from legallens.domain.models import LLMRequest, LLMResponse


class LLMClient(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse: ...


class NLIModel(Protocol):
    def score(self, premise: str, hypothesis: str) -> dict[str, float]:
        """Probability per label name, labels read from the model's id2label."""
        ...


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...


class OCREngine(Protocol):
    def extract_text(self, pdf_path: Path) -> str: ...
