"""BGE embedder over the local model directory (no download, no network).

The retrieval instruction goes on QUERIES ONLY. The prefix is the one in the local model
card (models/bge-small-en-v1.5/README.md, "query instruction for retrieval" column):
"Represent this sentence for searching relevant passages: ". Passages are embedded bare.

`embed()` applies no prefix (passages and offline builds); call `embed_query()` for search.
Vectors are L2-normalised, so inner product equals cosine similarity for FAISS IndexFlatIP.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def resolve_device(device: str | None = None) -> str:
    """Explicit device wins; otherwise CUDA when available, else CPU."""
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


class BgeEmbedder:
    def __init__(
        self, model_dir: Path, batch_size: int = 32, device: str | None = None
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._batch_size = batch_size
        self._model = SentenceTransformer(str(model_dir), device=resolve_device(device))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Passage-side embeddings: no instruction prefix is added."""
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in row] for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Query-side embedding with the BGE instruction prefix (queries only)."""
        return self.embed([QUERY_PREFIX + text])[0]
