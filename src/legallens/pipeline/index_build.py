"""Build, describe and verify one retrieval index variant (headings or text only).

Each variant has its own directory; chunk ids are identical across variants. The manifest
records the hashes the evaluation uses to refuse a stale index.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import yaml

from legallens.adapters.bm25_index import BM25Index
from legallens.domain.errors import RegCorpusError
from legallens.domain.ports import Embedder
from legallens.domain.regs import RegChunk
from legallens.stages.retrieve.text import indexed_chunks, indexed_text_sha256

INDEX_FILE = "regs.faiss"
BM25_FILE = "bm25.pkl"
MANIFEST_FILE = "manifest.json"
VARIANT_DIRS = {True: "headings", False: "text_only"}


def variant_dir(base: Path, headings: bool) -> Path:
    return base / VARIANT_DIRS[headings]


def pinned_models(lock: Path, ids: Sequence[str]) -> dict[str, str]:
    """Revisions pinned in configs/models.lock.yaml; never resolved over the network."""
    pinned: dict[str, Any] = yaml.safe_load(lock.read_text())["models"]
    missing = [i for i in ids if i not in pinned]
    if missing:
        raise RegCorpusError(f"{missing[0]} is not pinned in {lock.name}")
    return {i: str(pinned[i]) for i in ids}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_index(
    chunks: list[RegChunk],
    embedder: Embedder,
    headings: bool,
    out: Path,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Write FAISS + BM25 + manifest into `out`. `meta` = chunks_sha256 and models."""
    texts = indexed_chunks(chunks, headings)
    vectors = np.asarray(embedder.embed([c.text for c in texts]), dtype=np.float32)
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    lexical = BM25Index()
    lexical.add(texts)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / INDEX_FILE))
    lexical.save(out / BM25_FILE)
    manifest = {
        **meta,
        "variant": VARIANT_DIRS[headings],
        "index_headings": headings,
        "chunk_count": len(chunks),
        "dimension": int(vectors.shape[1]),
        "indexed_text_sha256": indexed_text_sha256(texts),
        "index_sha256": _sha256(out / INDEX_FILE),
        "bm25_sha256": _sha256(out / BM25_FILE),
        "files": {"index": INDEX_FILE, "bm25": BM25_FILE},
    }
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def check_manifest(
    index_dir: Path, chunks: list[RegChunk], headings: bool, expected: Mapping[str, Any]
) -> None:
    """Raise RegCorpusError unless the index was built from this corpus, rule and models.

    `expected` = chunks_sha256 and models (revisions pinned in models.lock.yaml).
    """
    path = index_dir / MANIFEST_FILE
    if not path.is_file():
        raise RegCorpusError(f"{index_dir.name}: no manifest; run scripts/build_regs_index.py")
    got = json.loads(path.read_text())
    texts_sha = indexed_text_sha256(indexed_chunks(chunks, headings))
    checks = {
        "chunks_sha256": got.get("chunks_sha256") == expected["chunks_sha256"],
        "chunk_count": got.get("chunk_count") == len(chunks),
        "index_headings": got.get("index_headings") is headings,
        "indexed_text_sha256": got.get("indexed_text_sha256") == texts_sha,
        "models": got.get("models") == expected["models"],
        "index_sha256": got.get("index_sha256") == _sha256(index_dir / INDEX_FILE),
        "bm25_sha256": got.get("bm25_sha256") == _sha256(index_dir / BM25_FILE),
    }
    stale = [name for name, ok in checks.items() if not ok]
    if stale:
        raise RegCorpusError(f"{index_dir.name} is stale ({', '.join(stale)}); rebuild the index")
