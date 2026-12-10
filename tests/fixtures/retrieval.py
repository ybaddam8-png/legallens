"""Fake retrieval stack pieces: no model weights, no network, clearly fake text."""

import datetime
from collections.abc import Sequence

from legallens.domain.regs import RegChunk
from tests.fixtures.regs import ACT, SHORT_TEXT


def make_chunk(
    chunk_id: str,
    section: str = "12",
    ordinal: int = 0,
    text: str = SHORT_TEXT,
    act: str = ACT,
) -> RegChunk:
    return RegChunk(
        chunk_id=chunk_id,
        act=act,
        section=section,
        heading="Test heading",
        date=datetime.date(2020, 1, 1),
        in_force_from=None,
        ordinal=ordinal,
        text=text,
    )


class FakeLexical:
    """Returns canned (chunk_id, score) hits per query and records the k it was asked for."""

    def __init__(self, hits: dict[str, list[tuple[str, float]]] | None = None) -> None:
        self._hits = hits or {}
        self.calls: list[tuple[str, int]] = []
        self.added: list[RegChunk] = []

    def add(self, chunks: Sequence[RegChunk]) -> None:
        self.added.extend(chunks)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        self.calls.append((query, k))
        return list(self._hits.get(query, []))[:k]


class FakeEmbedder:
    """Every text maps to the same vector, so dense ranking is set by corpus vectors."""

    def __init__(self, vector: Sequence[float] = (1.0, 0.0)) -> None:
        self._vector = list(vector)
        self.queries: list[str] = []
        self.embedded: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [list(self._vector) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return list(self._vector)


class FakeReranker:
    """Scores passages from a text->score table and records the passages it saw."""

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores
        self.passages: list[str] = []
        self.query: str | None = None

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        self.query = query
        self.passages = list(passages)
        return [self._scores[passage] for passage in passages]
