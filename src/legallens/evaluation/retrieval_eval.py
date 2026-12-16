"""Retrieval evaluation over hand-written section-level gold queries.

Scoring (fixed before any query existed): chunks collapse to distinct sections in rank order
(a section ranks at its first chunk, extra chunks of it are ignored); Recall@k = gold sections
found in the first k distinct sections / number of gold sections, averaged over queries; MRR =
1 / rank of the first gold section in the top-`eval_final_k` list, else 0.
Headline Recall@5 is computed on the pipeline's own final_k=5 chunks. Recall@5 over the
eval-only top-10 list is secondary. No query text is printed or written.
"""

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from legallens.config.settings import ROOT, Settings, load_settings
from legallens.domain.errors import GoldRetrievalError
from legallens.domain.regs import RegChunk, ScoredChunk
from legallens.evaluation import retrieval_report as rep
from legallens.evaluation.gold_retrieval import GoldQuery, read_gold
from legallens.evaluation.retrieval import mrr, recall_at_k
from legallens.evaluation.retrieval_stats import resample_indices
from legallens.stages.corpus.load import corpus_sha256, load_chunks

OUT_CSV = ROOT / "results" / "retrieval_eval.csv"
OUT_MD = ROOT / "results" / "retrieval_eval.md"
EMBED_ID = "BAAI/bge-small-en-v1.5"
RERANK_ID = "BAAI/bge-reranker-base"
ARMS = ("hybrid_rerank", "hybrid", "dense_only", "bm25_only", "hybrid_rerank_text_only")
EXTRA_KS = (1, 3, 10)
Retrieve = Callable[[str], Sequence[ScoredChunk]]


def metric_names(head_k: int) -> dict[str, str]:
    return {"headline": f"R@{head_k}_headline", "secondary": f"R@{head_k}_top10_secondary"}


def score_arm(
    retrieve: Retrieve, gold: Sequence[GoldQuery], by_id: Mapping[str, RegChunk], head_k: int
) -> dict[str, NDArray[np.float64]]:
    """Per-query metric arrays for one arm. `retrieve` returns the eval-only top-10 list."""
    names = metric_names(head_k)
    out: dict[str, list[float]] = {
        names["headline"]: [], names["secondary"]: [], "MRR": [], **{f"R@{k}": [] for k in EXTRA_KS}
    }
    for q in gold:
        results = list(retrieve(q.query))
        gold_sections = q.sections
        head = results[:head_k]
        out[names["headline"]].append(recall_at_k(head, gold_sections, head_k, chunks_by_id=by_id))
        out[names["secondary"]].append(
            recall_at_k(results, gold_sections, head_k, chunks_by_id=by_id)
        )
        out["MRR"].append(mrr(results, gold_sections, chunks_by_id=by_id))
        for k in EXTRA_KS:
            out[f"R@{k}"].append(recall_at_k(results, gold_sections, k, chunks_by_id=by_id))
    return {name: np.asarray(v, dtype=np.float64) for name, v in out.items()}


def evaluate(
    retrievers: Mapping[str, Retrieve],
    gold: Sequence[GoldQuery],
    by_id: Mapping[str, RegChunk],
    settings: Settings,
) -> list[rep.Row]:
    head_k = settings.retrieval_final_k
    eval_k = settings.retrieval_eval_final_k
    if eval_k <= head_k or eval_k < max(EXTRA_KS):
        raise GoldRetrievalError("retrieval_eval_final_k must be >= 10 and above retrieval_final_k")
    per_arm = {arm: score_arm(retrievers[arm], gold, by_id, head_k) for arm in ARMS}
    idx = resample_indices(len(gold), settings.random_seed)
    names = metric_names(head_k)
    return rep.build_rows(per_arm, idx, [names["headline"], "MRR"])


def run_retrieval(gold_path: Path) -> int:
    from legallens.adapters.embed_bge import BgeEmbedder
    from legallens.adapters.rerank_bge import BgeReranker
    from legallens.pipeline.index_build import pinned_models, variant_dir
    from legallens.pipeline.retrieval import HybridRetriever, RetrievalLimits
    from legallens.pipeline.stack import load_stack

    settings = load_settings()
    chunks = load_chunks(settings.regs_chunks_path)
    chash = corpus_sha256(settings.regs_chunks_path)
    gold, n_smoke = read_gold(gold_path, chunks, chash)
    expected = {
        "chunks_sha256": chash,
        "models": pinned_models(ROOT / "configs" / "models.lock.yaml", [EMBED_ID, RERANK_ID]),
    }
    models = (BgeEmbedder(ROOT / "models" / "bge-small-en-v1.5"),
              BgeReranker(ROOT / "models" / "bge-reranker-base"))
    limits = dataclasses.replace(
        RetrievalLimits.from_settings(settings), final_k=settings.retrieval_eval_final_k
    )
    runners = {
        headings: HybridRetriever(
            load_stack(
                chunks, variant_dir(settings.regs_index_dir, headings), headings, models, expected
            ),
            limits,
        )
        for headings in (True, False)
    }
    retrievers = {arm: bind(runners[True], arm) for arm in ARMS[:4]}
    retrievers["hybrid_rerank_text_only"] = bind(runners[False], "hybrid_rerank")
    rows = evaluate(retrievers, gold, {c.chunk_id: c for c in chunks}, settings)
    gold_hash = corpus_sha256(gold_path)
    rep.write_csv(OUT_CSV, rows, (chash, gold_hash))
    rep.write_markdown(OUT_MD, rows, notes(settings, len(gold), n_smoke, (chash, gold_hash)))
    print(f"n={len(gold)} smoke_only_skipped={n_smoke} wrote {OUT_CSV.name} and {OUT_MD.name}")
    return 0


def bind(runner: Any, arm: str) -> Retrieve:
    return lambda query: runner.retrieve_arm(arm, query)


def notes(settings: Settings, n: int, n_smoke: int, hashes: tuple[str, str]) -> list[str]:
    h = metric_names(settings.retrieval_final_k)
    return [
        f"n = {n} queries (smoke_only skipped: {n_smoke}); bootstrap 1000 resamples, "
        f"seed {settings.random_seed}, 95% percentile CI, same resamples for every row.",
        f"corpus_sha256 {hashes[0]}; gold_sha256 {hashes[1]}",
        f"Headline arm: hybrid_rerank on heading-prefixed indexes (retrieval_index_headings). "
        f"Headline metric `{h['headline']}`: sections found in the pipeline's own "
        f"final_k={settings.retrieval_final_k} chunks. `{h['secondary']}` and R@1/R@3/R@10/MRR "
        f"use the eval-only final_k={settings.retrieval_eval_final_k} list (secondary).",
        "Ablation: hybrid_rerank_text_only uses text-only indexes. Arms bm25_only, dense_only "
        "and hybrid (no rerank) run on the heading indexes.",
    ]
