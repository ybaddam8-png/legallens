import pytest

from legallens.domain.regs import ScoredChunk
from legallens.evaluation.retrieval import mrr, recall_at_k, section_ranking
from tests.fixtures.regs import ACT, OTHER_ACT
from tests.fixtures.retrieval import make_chunk

CHUNKS = {
    chunk.chunk_id: chunk
    for chunk in [
        make_chunk("a12-0", section="12"),
        make_chunk("a12-1", section="12", ordinal=1),
        make_chunk("a15-0", section="15"),
        make_chunk("a18-0", section="18"),
        make_chunk("b12-0", act=OTHER_ACT, section="12"),
    ]
}
RESULTS = [
    ScoredChunk(chunk_id="a12-0", score=0.9),
    ScoredChunk(chunk_id="a15-0", score=0.8),
    ScoredChunk(chunk_id="a12-1", score=0.7),
    ScoredChunk(chunk_id="a18-0", score=0.6),
]


def test_section_ranking_dedupes_chunks_of_one_section() -> None:
    assert section_ranking(RESULTS, CHUNKS) == [
        (ACT, "12"),
        (ACT, "15"),
        (ACT, "18"),
    ]


def test_recall_at_k_counts_sections_not_chunks() -> None:
    gold = {(ACT, "12"), (ACT, "15")}
    assert recall_at_k(RESULTS, gold, 1, chunks_by_id=CHUNKS) == pytest.approx(0.5)
    assert recall_at_k(RESULTS, gold, 2, chunks_by_id=CHUNKS) == pytest.approx(1.0)


def test_recall_at_k_ignores_gold_itself_being_beyond_k() -> None:
    gold = {(ACT, "18")}
    assert recall_at_k(RESULTS, gold, 2, chunks_by_id=CHUNKS) == pytest.approx(0.0)
    assert recall_at_k(RESULTS, gold, 3, chunks_by_id=CHUNKS) == pytest.approx(1.0)


def test_recall_at_k_is_zero_for_unretrieved_gold() -> None:
    assert recall_at_k(RESULTS, {(OTHER_ACT, "12")}, 10, chunks_by_id=CHUNKS) == 0.0


def test_mrr_uses_the_first_gold_section() -> None:
    assert mrr(RESULTS, {(ACT, "12")}, chunks_by_id=CHUNKS) == pytest.approx(1.0)
    assert mrr(RESULTS, {(ACT, "15")}, chunks_by_id=CHUNKS) == pytest.approx(0.5)
    assert mrr(RESULTS, {(ACT, "18")}, chunks_by_id=CHUNKS) == pytest.approx(1 / 3)


def test_mrr_is_zero_when_no_gold_section_was_retrieved() -> None:
    assert mrr(RESULTS, {(OTHER_ACT, "12")}, chunks_by_id=CHUNKS) == 0.0


def test_empty_gold_and_bad_k_raise() -> None:
    with pytest.raises(ValueError, match="gold_sections is empty"):
        recall_at_k(RESULTS, [], 3, chunks_by_id=CHUNKS)
    with pytest.raises(ValueError, match="k must be positive"):
        recall_at_k(RESULTS, {(ACT, "12")}, 0, chunks_by_id=CHUNKS)
