import hashlib
from typing import Any

from legallens.stages.claims.sampling import Rule, eligible, rank_clauses, split_contracts

CATS = ["Alpha", "Beta", "Gamma"]


def _rows() -> list[dict[str, Any]]:
    rows = []
    for c in range(10):
        for k in range(6):
            labels = [int(k % 3 == 0), int(k % 3 == 1), int(k % 3 == 2)]
            if k == 5:
                labels = [0, 0, 0]
            rows.append(
                {
                    "contract_id": f"k{c:02d}", "clause_id": f"c{k:04d}", "span": [0, 10],
                    "labels": labels, "text": " ".join(["w"] * (20 + 12 * k + c)),
                }
            )
    return rows


def test_split_is_seeded_disjoint_and_half_rounded_up() -> None:
    ids = [f"k{i:02d}" for i in range(9)]
    dev, ev = split_contracts(ids, 42)
    assert (len(dev), len(ev)) == (5, 4)
    assert not set(dev) & set(ev)
    assert sorted(dev + ev) == ids
    assert split_contracts(reversed(ids), 42) == (dev, ev)
    assert split_contracts(ids, 7) != (dev, ev)


def test_eligible_needs_a_label_and_word_bounds_on_canonical_text() -> None:
    rule = Rule(min_words=30, max_words=60)
    got = eligible(_rows(), CATS, rule)
    assert got
    assert all(30 <= c.words <= 60 for c in got)
    assert all(c.clause_id != "c0005" for c in got)
    row = next(
        r for r in _rows()
        if (r["contract_id"], r["clause_id"]) == (got[0].contract_id, got[0].clause_id)
    )
    assert got[0].clause_sha256 == hashlib.sha256(row["text"].encode()).hexdigest()
    assert {c.category for c in got} <= set(CATS)


def test_ranking_is_deterministic_capped_and_round_robin() -> None:
    rule = Rule(min_words=1, max_words=999, cap_per_contract=2)
    cands = eligible(_rows(), CATS, rule)
    contracts = [f"k{i:02d}" for i in range(4)]
    a = rank_clauses(cands, contracts, 8, rule, "dev")
    assert a == rank_clauses(reversed(cands), contracts, 8, rule, "dev")
    assert len(a) == 8
    assert {c.contract_id for c in a} <= set(contracts)
    assert max(sum(c.contract_id == k for c in a) for k in contracts) <= 2
    assert {c.category for c in a[:3]} == set(CATS)
    assert a != rank_clauses(cands, contracts, 8, rule, "eval")


def test_a_prefix_of_a_longer_ranking_is_the_shorter_ranking() -> None:
    rule = Rule(min_words=1, max_words=999, cap_per_contract=3)
    cands = eligible(_rows(), CATS, rule)
    contracts = [f"k{i:02d}" for i in range(6)]
    assert rank_clauses(cands, contracts, 12, rule, "dev")[:7] == rank_clauses(
        cands, contracts, 7, rule, "dev"
    )


def test_ranking_stops_when_the_cap_exhausts_the_pool() -> None:
    rule = Rule(min_words=1, max_words=999, cap_per_contract=1)
    cands = eligible(_rows(), CATS, rule)
    assert len(rank_clauses(cands, ["k00", "k01"], 50, rule, "dev")) == 2
