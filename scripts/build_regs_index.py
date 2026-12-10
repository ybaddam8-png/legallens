"""Build the retrieval index (FAISS + BM25) from data/regs/chunks.jsonl.

Prints only counts, file hashes and model revisions; never chunk text. Vectors are
L2-normalised before entering IndexFlatIP, so inner product equals cosine similarity.
Requires the local models/bge-small-en-v1.5 weights; nothing is downloaded.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import yaml

from legallens.adapters.bm25_index import BM25Index
from legallens.adapters.embed_bge import BgeEmbedder
from legallens.config.settings import ROOT, load_settings
from legallens.domain.errors import RegCorpusError
from legallens.domain.regs import RegChunk

SETTINGS = load_settings()
CHUNKS_PATH = SETTINGS.regs_chunks_path
INDEX_DIR = SETTINGS.regs_index_dir
BATCH_SIZE = SETTINGS.retrieval_embed_batch_size
MODELS_DIR = ROOT / "models"
MODEL_LOCK = ROOT / "configs" / "models.lock.yaml"
EMBED_ID = "BAAI/bge-small-en-v1.5"
RERANK_ID = "BAAI/bge-reranker-base"
INDEX_FILE = "regs.faiss"
BM25_FILE = "bm25.pkl"
MANIFEST_FILE = "manifest.json"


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


def revision(model_id: str) -> str:
    """Revision pinned in configs/models.lock.yaml; never resolved over the network."""
    models: dict[str, Any] = yaml.safe_load(MODEL_LOCK.read_text())["models"]
    if model_id not in models:
        raise RegCorpusError(f"{model_id} is not pinned in {MODEL_LOCK.name}")
    return str(models[model_id])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    chunks = load_chunks(CHUNKS_PATH)
    embedder = BgeEmbedder(MODELS_DIR / "bge-small-en-v1.5", batch_size=BATCH_SIZE)
    vectors = np.asarray(embedder.embed([chunk.text for chunk in chunks]), dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    lexical = BM25Index()
    lexical.add(chunks)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_DIR / INDEX_FILE))
    lexical.save(INDEX_DIR / BM25_FILE)
    manifest = {
        "chunk_count": len(chunks),
        "dimension": int(vectors.shape[1]),
        "chunks_sha256": _sha256(CHUNKS_PATH),
        "index_sha256": _sha256(INDEX_DIR / INDEX_FILE),
        "bm25_sha256": _sha256(INDEX_DIR / BM25_FILE),
        "files": {"index": INDEX_FILE, "bm25": BM25_FILE},
        "models": {
            EMBED_ID: revision(EMBED_ID),
            RERANK_ID: revision(RERANK_ID),
        },
    }
    (INDEX_DIR / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"chunks: {len(chunks)}")
    print(f"dimension: {vectors.shape[1]}")
    print(f"chunks sha256: {manifest['chunks_sha256']}")
    print(f"index sha256: {manifest['index_sha256']}")
    print(f"bm25 sha256: {manifest['bm25_sha256']}")
    for model_id in (EMBED_ID, RERANK_ID):
        print(f"{model_id}@{manifest['models'][model_id]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
