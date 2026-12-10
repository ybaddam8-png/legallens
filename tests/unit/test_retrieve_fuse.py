import pytest

from legallens.stages.retrieve.fuse import reciprocal_rank_fusion
from legallens.stages.retrieve.hybrid import rank_ids, select_top


def test_rrf_hand_computed() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    scores = dict(fused)
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 62)
    assert [chunk_id for chunk_id, _ in fused] == ["b", "a", "c"]


def test_rrf_default_k_is_60() -> None:
    assert dict(reciprocal_rank_fusion([["a"]]))["a"] == pytest.approx(1 / 61)


def test_rrf_ranks_start_at_one() -> None:
    fused = reciprocal_rank_fusion([["first", "second"]], k=10)
    scores = dict(fused)
    assert scores["first"] == pytest.approx(1 / 11)
    assert scores["second"] == pytest.approx(1 / 12)


def test_rrf_ties_break_by_chunk_id() -> None:
    fused = reciprocal_rank_fusion([["zeta"], ["alpha"]], k=60)
    assert [chunk_id for chunk_id, _ in fused] == ["alpha", "zeta"]
    assert fused[0][1] == pytest.approx(fused[1][1])


def test_rrf_ids_in_several_lists_accumulate_once() -> None:
    fused = reciprocal_rank_fusion([["a"], ["a"]], k=60)
    assert [chunk_id for chunk_id, _ in fused] == ["a"]
    assert fused[0][1] == pytest.approx(2 / 61)


@pytest.mark.parametrize("k", [0, -1])
def test_rrf_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        reciprocal_rank_fusion([["a"]], k)


def test_rank_ids_truncates_best_first() -> None:
    hits = [("b", 3.0), ("a", 2.0), ("c", 1.0)]
    assert rank_ids(hits, 2) == ["b", "a"]


def test_select_top_orders_by_rerank_score() -> None:
    fused = [("a", 0.03), ("b", 0.02), ("c", 0.01)]
    assert select_top(fused, {"a": 0.1, "b": 0.9, "c": 0.5}, 2) == [("b", 0.9), ("c", 0.5)]


def test_select_top_ties_break_by_chunk_id() -> None:
    fused = [("b", 0.03), ("a", 0.02)]
    assert select_top(fused, {"a": 0.5, "b": 0.5}, 2) == [("a", 0.5), ("b", 0.5)]


def test_select_top_ignores_scores_outside_the_candidate_set() -> None:
    fused = [("a", 0.03)]
    assert select_top(fused, {"a": 0.2, "zzz": 99.0}, 5) == [("a", 0.2)]


def test_select_top_rejects_a_missing_score() -> None:
    with pytest.raises(ValueError, match="no rerank score"):
        select_top([("a", 0.03), ("b", 0.02)], {"a": 0.2}, 2)


def test_select_top_requires_positive_top_n() -> None:
    with pytest.raises(ValueError, match="top_n must be positive"):
        select_top([("a", 0.03)], {"a": 0.2}, 0)
