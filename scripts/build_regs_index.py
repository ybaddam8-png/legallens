"""Build the retrieval index variants (FAISS + BM25) from data/regs/chunks.jsonl.

--variant headings|text_only|both (default: the retrieval_index_headings setting). Each variant
goes to its own directory under regs_index_dir. Prints only counts, file hashes and model
revisions; never chunk text. Needs the local models/bge-small-en-v1.5 weights; no download.
"""

import argparse
import sys
from pathlib import Path

from legallens.adapters.embed_bge import BgeEmbedder
from legallens.config.settings import ROOT, load_settings
from legallens.pipeline.index_build import build_index, pinned_models, variant_dir
from legallens.stages.corpus.load import corpus_sha256, load_chunks

MODELS_DIR = ROOT / "models"
MODEL_LOCK = ROOT / "configs" / "models.lock.yaml"
EMBED_ID = "BAAI/bge-small-en-v1.5"
RERANK_ID = "BAAI/bge-reranker-base"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("headings", "text_only", "both"))
    args = p.parse_args(argv)
    settings = load_settings()
    chosen = args.variant or ("headings" if settings.retrieval_index_headings else "text_only")
    flags = [True, False] if chosen == "both" else [chosen == "headings"]
    chunks = load_chunks(settings.regs_chunks_path)
    embedder = BgeEmbedder(
        MODELS_DIR / "bge-small-en-v1.5", batch_size=settings.retrieval_embed_batch_size
    )
    meta = {
        "chunks_sha256": corpus_sha256(settings.regs_chunks_path),
        "models": pinned_models(MODEL_LOCK, [EMBED_ID, RERANK_ID]),
    }
    print(f"chunks: {len(chunks)}")
    for headings in flags:
        out: Path = variant_dir(settings.regs_index_dir, headings)
        m = build_index(chunks, embedder, headings, out, meta)
        print(f"{m['variant']}: dim {m['dimension']} index {m['index_sha256'][:16]} "
              f"bm25 {m['bm25_sha256'][:16]} texts {m['indexed_text_sha256'][:16]}")
    print(f"chunks sha256: {meta['chunks_sha256']}")
    for model_id in (EMBED_ID, RERANK_ID):
        print(f"{model_id}@{meta['models'][model_id]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
