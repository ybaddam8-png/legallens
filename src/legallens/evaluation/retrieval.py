"""Section-level retrieval metrics. No gold data here; callers pass section keys.

A section is (act, section). Chunks sharing a section count once, at the rank of the first
chunk of that section, because chunks only exist to bound length (decision 7).
"""

from collections.abc import Collection, Mapping, Sequence

from legallens.domain.regs import RegChunk, ScoredChunk

SectionKey = tuple[str, str]


def section_ranking(
    results: Sequence[ScoredChunk], chunks_by_id: Mapping[str, RegChunk]
) -> list[SectionKey]:
    """Retrieved sections in rank order, each appearing once."""
    seen: set[SectionKey] = set()
    ranking: list[SectionKey] = []
    for result in results:
        chunk = chunks_by_id[result.chunk_id]
        key = (chunk.act, chunk.section)
        if key not in seen:
            seen.add(key)
            ranking.append(key)
    return ranking


def _gold(gold_sections: Collection[SectionKey]) -> frozenset[SectionKey]:
    if not gold_sections:
        raise ValueError("gold_sections is empty")
    return frozenset(gold_sections)


def recall_at_k(
    results: Sequence[ScoredChunk],
    gold_sections: Collection[SectionKey],
    k: int,
    *,
    chunks_by_id: Mapping[str, RegChunk],
) -> float:
    """Share of gold sections found in the first k retrieved sections."""
    if k < 1:
        raise ValueError("k must be positive")
    gold = _gold(gold_sections)
    found = sum(key in gold for key in section_ranking(results, chunks_by_id)[:k])
    return found / len(gold)


def mrr(
    results: Sequence[ScoredChunk],
    gold_sections: Collection[SectionKey],
    *,
    chunks_by_id: Mapping[str, RegChunk],
) -> float:
    """Reciprocal rank of the first gold section, or 0.0 when none was retrieved."""
    gold = _gold(gold_sections)
    for rank, key in enumerate(section_ranking(results, chunks_by_id), start=1):
        if key in gold:
            return 1.0 / rank
    return 0.0
