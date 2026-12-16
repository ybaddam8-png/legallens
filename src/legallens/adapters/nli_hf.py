"""DeBERTa-v3 MNLI/FEVER/ANLI scorer over the local pinned snapshot (no download).

Label names come from the model's id2label, never from fixed indices. A pair longer than the
model limit raises EvidenceTooLongError; nothing is truncated. Text is passed to the model only.
"""

from collections.abc import Mapping
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from legallens.adapters.embed_bge import resolve_device
from legallens.domain.errors import EvidenceTooLongError, NLILabelError

REQUIRED = frozenset({"entailment", "neutral", "contradiction"})


def label_names(id2label: Mapping[int, str]) -> dict[int, str]:
    """Lower-cased label per output index; raises unless all three NLI labels are present."""
    names = {int(i): str(name).lower() for i, name in id2label.items()}
    if not REQUIRED <= set(names.values()) or len(set(names.values())) != len(names):
        raise NLILabelError("model id2label must name entailment, neutral and contradiction once")
    return names


class HfNli:
    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        ).to(self._device)
        self._model.eval()
        self._names = label_names(self._model.config.id2label)
        self._max_len = int(self._model.config.max_position_embeddings)

    def score(self, premise: str, hypothesis: str) -> dict[str, float]:
        enc = self._tokenizer(premise, hypothesis, truncation=False, return_tensors="pt")
        length = int(enc["input_ids"].shape[1])
        if length > self._max_len:
            raise EvidenceTooLongError(f"pair has {length} wordpieces, limit {self._max_len}")
        with torch.no_grad():
            logits = self._model(**{k: v.to(self._device) for k, v in enc.items()})[0][0]
        probs = torch.softmax(logits.float(), dim=-1).tolist()
        return {self._names[i]: float(p) for i, p in enumerate(probs)}
