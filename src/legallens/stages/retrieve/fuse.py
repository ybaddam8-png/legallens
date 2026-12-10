"""Reciprocal rank fusion. Pure: plain sequences in, plain tuples out."""

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """score(id) = sum over rankings of 1 / (k + rank), rank starting at 1.

    A chunk in several rankings accumulates; scores tie-broken by chunk_id.
    """
    if k < 1:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
