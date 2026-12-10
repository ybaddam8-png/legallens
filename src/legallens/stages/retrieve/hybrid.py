"""Pure ranking helpers around fusion and reranking: plain lists and dicts only."""

from collections.abc import Mapping, Sequence


def rank_ids(hits: Sequence[tuple[str, float]], k: int) -> list[str]:
    """Chunk ids from a scored hit list, best first, truncated to k."""
    if k < 1:
        raise ValueError("k must be positive")
    return [chunk_id for chunk_id, _ in hits[:k]]


def select_top(
    fused: Sequence[tuple[str, float]],
    rerank_scores: Mapping[str, float],
    top_n: int,
) -> list[tuple[str, float]]:
    """Order the fused candidates by reranker score, ties by chunk_id, then keep top_n.

    `fused` fixes the candidate set (usually the fused top-20). A candidate without a
    rerank score means the caller skipped a passage, so it raises instead of guessing.
    """
    if top_n < 1:
        raise ValueError("top_n must be positive")
    missing = [chunk_id for chunk_id, _ in fused if chunk_id not in rerank_scores]
    if missing:
        raise ValueError(f"no rerank score for {len(missing)} candidates: {missing[:3]}")
    ranked = sorted(
        ((chunk_id, rerank_scores[chunk_id]) for chunk_id, _ in fused),
        key=lambda item: (-item[1], item[0]),
    )
    return ranked[:top_n]
