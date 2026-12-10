"""BGE cross-encoder reranker over the local model directory (no download).

One float per passage, in input order. Raw logits are kept (activation is the identity) so
near-tied scores do not collapse under a sigmoid. Text is passed to the model, never logged.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from legallens.adapters.embed_bge import resolve_device


class BgeReranker:
    def __init__(
        self, model_dir: Path, batch_size: int = 16, device: str | None = None
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self._batch_size = batch_size
        self._model = CrossEncoder(
            str(model_dir), device=resolve_device(device), activation_fn=torch.nn.Identity()
        )

    def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict(
            [(query, passage) for passage in passages],
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(score) for score in scores]
