"""The one place that decides what text is indexed: heading + text, or text only."""

import hashlib
from collections.abc import Sequence

from legallens.domain.regs import RegChunk


def indexed_chunks(chunks: Sequence[RegChunk], headings: bool) -> list[RegChunk]:
    """Copies whose `text` is what BM25, the dense index and the reranker all see.

    Chunk ids, act, section and order are unchanged. An empty heading adds nothing.
    """
    if not headings:
        return list(chunks)
    return [
        c.model_copy(update={"text": f"{c.heading}\n{c.text}" if c.heading.strip() else c.text})
        for c in chunks
    ]


def indexed_text_sha256(chunks: Sequence[RegChunk]) -> str:
    """Hash of (chunk_id, indexed text) in order; detects an index built with another rule."""
    digest = hashlib.sha256()
    for c in chunks:
        digest.update(f"{c.chunk_id}\x1f{c.text}\x1e".encode())
    return digest.hexdigest()
