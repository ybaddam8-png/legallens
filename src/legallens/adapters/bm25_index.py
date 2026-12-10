"""BM25 lexical index over RegChunks (adapter; stages never see it).

Tokens are lowercase word tokens; punctuation is dropped. Scores never appear in logs.
"""

import pickle
import re
from collections.abc import Sequence
from pathlib import Path

import structlog
from rank_bm25 import BM25Okapi

from legallens.domain.regs import RegChunk

log = structlog.get_logger()
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25Index:
    """BM25Okapi over chunk texts. Ties break by chunk_id so ranking is deterministic."""

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._tokens: list[list[str]] = []
        self._vocab: list[set[str]] = []
        self._bm25: BM25Okapi | None = None

    def add(self, chunks: Sequence[RegChunk]) -> None:
        """Append chunks and rebuild; only chunk text is read, never stored in a log."""
        for chunk in chunks:
            tokens = tokenize(chunk.text)
            self._ids.append(chunk.chunk_id)
            self._tokens.append(tokens)
            self._vocab.append(set(tokens))
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None
        log.info("bm25_add", chunks=len(self._ids))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Best-first among chunks sharing a query token, at most k.

        Token overlap decides candidacy, not the sign of the score: on a small corpus a
        term's idf can be zero or negative, so a real match can score 0 or below. Ties
        break by chunk_id.
        """
        if k < 1:
            raise ValueError("k must be positive")
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        wanted = set(tokens)
        scores = self._bm25.get_scores(tokens)
        hits = [
            (chunk_id, float(score))
            for chunk_id, score, vocab in zip(self._ids, scores, self._vocab, strict=True)
            if wanted & vocab
        ]
        hits.sort(key=lambda hit: (-hit[1], hit[0]))
        return hits[:k]

    def save(self, path: Path) -> None:
        """Pickle ids and token lists; the BM25 model is rebuilt on load, not pickled."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.tmp")
        with tmp.open("wb") as handle:
            pickle.dump({"chunk_ids": self._ids, "tokens": self._tokens}, handle, protocol=4)
        tmp.replace(path)

    def load(self, path: Path) -> None:
        with path.open("rb") as handle:
            payload = pickle.load(handle)  # local cache file, written by save()
        self._ids = [str(chunk_id) for chunk_id in payload["chunk_ids"]]
        self._tokens = [[str(token) for token in tokens] for tokens in payload["tokens"]]
        self._vocab = [set(tokens) for tokens in self._tokens]
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None
        log.info("bm25_load", chunks=len(self._ids))
