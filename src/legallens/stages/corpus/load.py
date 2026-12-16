"""Read the frozen regulatory corpus (data/regs/chunks.jsonl) and hash it."""

import hashlib
from pathlib import Path

from legallens.domain.errors import RegCorpusError
from legallens.domain.regs import RegChunk


def load_chunks(path: Path) -> list[RegChunk]:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; build the corpus first with scripts/build_regs_corpus.py"
        )
    chunks = [
        RegChunk.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    if not chunks:
        raise RegCorpusError(f"{path} holds no chunks")
    return chunks


def corpus_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
