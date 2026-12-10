"""Load the built regulatory index and print the top-k for one query.

Prints chunk_id, act, section and score only; chunk text is never printed. Requires the
local BGE weights in models/ and an index built by scripts/build_regs_index.py.
"""

import argparse
import sys
from pathlib import Path

import faiss

from legallens.adapters.bm25_index import BM25Index
from legallens.adapters.embed_bge import BgeEmbedder
from legallens.adapters.rerank_bge import BgeReranker
from legallens.config.settings import ROOT, load_settings
from legallens.domain.regs import RegChunk
from legallens.pipeline.retrieval import HybridRetriever, RetrievalLimits, RetrievalStack

INDEX_FILE = "regs.faiss"
BM25_FILE = "bm25.pkl"


def _load_chunks(path: Path) -> list[RegChunk]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; build the corpus first")
    return [
        RegChunk.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _stack(chunks: list[RegChunk], index: faiss.Index, index_dir: Path) -> RetrievalStack:
    lexical = BM25Index()
    lexical.load(index_dir / BM25_FILE)
    return RetrievalStack(
        lexical=lexical,
        embedder=BgeEmbedder(ROOT / "models" / "bge-small-en-v1.5"),
        reranker=BgeReranker(ROOT / "models" / "bge-reranker-base"),
        index=index,
        chunks=chunks,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retrieve_demo")
    parser.add_argument("--query", required=True, help="query text; never echoed back")
    args = parser.parse_args(argv)
    settings = load_settings()
    chunks = _load_chunks(settings.regs_chunks_path)
    index = faiss.read_index(str(settings.regs_index_dir / INDEX_FILE))
    retriever = HybridRetriever(
        _stack(chunks, index, settings.regs_index_dir), RetrievalLimits.from_settings(settings)
    )
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for scored in retriever.retrieve(args.query):
        chunk = by_id[scored.chunk_id]
        print(f"{chunk.chunk_id}\t{chunk.act}\tsection {chunk.section}\t{scored.score:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
