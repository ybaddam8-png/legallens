"""Per-stage retrieval ranks for a few queries (diagnosis only).

Prints chunk ids, ranks and scores; never prints chunk or query text.
"""

import argparse
import sys

import faiss

from legallens.adapters.bm25_index import BM25Index
from legallens.adapters.embed_bge import BgeEmbedder
from legallens.adapters.rerank_bge import BgeReranker
from legallens.config.settings import ROOT, load_settings
from legallens.domain.regs import RegChunk
from legallens.pipeline.retrieval import (
    HybridRetriever,
    RetrievalLimits,
    RetrievalStack,
    _dense_hits,
)
from legallens.stages.retrieve.fuse import reciprocal_rank_fusion

INDEX_FILE = "regs.faiss"
BM25_FILE = "bm25.pkl"
TOP_SHOWN = 8


def _ranks(hits: list[tuple[str, float]]) -> dict[str, int]:
    return {cid: i + 1 for i, (cid, _) in enumerate(hits)}


def _show(idx: int, query: str, expect: str, stack: RetrievalStack, rt: HybridRetriever) -> None:
    n = len(stack.chunks)
    bm_hits = stack.lexical.search(query, n)
    de_hits = _dense_hits(stack, query, n)
    fused = reciprocal_rank_fusion([[c for c, _ in bm_hits], [c for c, _ in de_hits]], 60)
    pool = [c for c, _ in fused][:20]
    scores = stack.reranker.rerank(query, rt._passages(pool))
    logits = dict(zip(pool, scores, strict=True))
    order = sorted(pool, key=lambda c: -logits[c])
    bm, de, fu = _ranks(bm_hits), _ranks(de_hits), _ranks(fused)
    rr = {c: i + 1 for i, c in enumerate(order)}
    wanted = [c.chunk_id for c in stack.chunks if c.section in expect.split(",")]
    print(f"Q{idx}  expected sections: {expect}")
    print("  chunk\tbm25\tdense\tfused\trerank\tlogit")
    for cid in dict.fromkeys(order[:TOP_SHOWN] + wanted):
        mark = "*" if cid in wanted else " "
        print(
            f" {mark}{cid}\t{bm.get(cid, '-')}\t{de.get(cid, '-')}\t{fu.get(cid, '-')}\t"
            f"{rr.get(cid, '-')}\t{logits.get(cid, float('nan')):.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="diagnose_retrieval")
    parser.add_argument("--query", action="append", required=True)
    parser.add_argument("--expect", action="append", required=True)
    args = parser.parse_args(argv)
    if len(args.query) != len(args.expect):
        parser.error("need one --expect per --query")
    settings = load_settings()
    lines = settings.regs_chunks_path.read_text().splitlines()
    chunks = [RegChunk.model_validate_json(ln) for ln in lines if ln.strip()]
    index = faiss.read_index(str(settings.regs_index_dir / INDEX_FILE))
    lexical = BM25Index()
    lexical.load(settings.regs_index_dir / BM25_FILE)
    stack = RetrievalStack(
        lexical=lexical,
        embedder=BgeEmbedder(ROOT / "models" / "bge-small-en-v1.5"),
        reranker=BgeReranker(ROOT / "models" / "bge-reranker-base"),
        index=index,
        chunks=chunks,
    )
    rt = HybridRetriever(stack, RetrievalLimits.from_settings(settings))
    first = chunks[0]
    print("heading in reranker passage:", first.heading in rt._passages([first.chunk_id])[0])
    for i, (q, e) in enumerate(zip(args.query, args.expect, strict=True), start=1):
        _show(i, q, e, stack, rt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
