import hashlib
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple


class Rule(NamedTuple):
    """Pre-registered sampling rule; every value lands in the manifest."""

    seed: int = 42
    min_words: int = 30
    max_words: int = 250
    cap_per_contract: int = 4
    dev_ranked: int = 80
    eval_ranked: int = 45


class Candidate(NamedTuple):
    contract_id: str
    clause_id: str
    span: tuple[int, int]
    clause_sha256: str
    words: int
    category: str


def split_contracts(ids: Iterable[str], seed: int) -> tuple[list[str], list[str]]:
    """Sorted, seeded shuffle; the first half (rounded up) is dev, the rest eval."""
    ordered = sorted(set(ids))
    random.Random(seed).shuffle(ordered)
    cut = (len(ordered) + 1) // 2
    return sorted(ordered[:cut]), sorted(ordered[cut:])


def _primary(labels: Sequence[int], categories: Sequence[str], totals: Sequence[int]) -> str:
    """The clause's label that is rarest in the pool; ties go to the alphabetically first."""
    hot = [i for i, v in enumerate(labels) if v]
    return categories[min(hot, key=lambda i: (totals[i], categories[i]))]


def eligible(
    rows: Sequence[Mapping[str, Any]], categories: Sequence[str], rule: Rule
) -> list[Candidate]:
    """Rows are val rows plus canonical `text`. At least one CUAD label, word bounds inclusive."""
    totals = [sum(r["labels"][i] for r in rows) for i in range(len(categories))]
    out = []
    for r in rows:
        words = len(r["text"].split())
        if any(r["labels"]) and rule.min_words <= words <= rule.max_words:
            out.append(
                Candidate(
                    r["contract_id"],
                    r["clause_id"],
                    (r["span"][0], r["span"][1]),
                    hashlib.sha256(r["text"].encode()).hexdigest(),
                    words,
                    _primary(r["labels"], categories, totals),
                )
            )
    return out


def rank_clauses(
    cands: Iterable[Candidate], contracts: Iterable[str], n: int, rule: Rule, tag: str
) -> list[Candidate]:
    """Ranked picks: round-robin over primary categories (rarest first), seeded, capped.

    Any prefix of the result is itself stratified, so reserve ranks are unlocked in order.
    """
    allowed = set(contracts)
    groups: dict[str, list[Candidate]] = defaultdict(list)
    for c in sorted(cands):
        if c.contract_id in allowed:
            groups[c.category].append(c)
    rng = random.Random(f"{rule.seed}:{tag}")
    for name in sorted(groups):
        rng.shuffle(groups[name])
    order = sorted(groups, key=lambda name: (len(groups[name]), name))
    taken: dict[str, int] = defaultdict(int)
    picked: list[Candidate] = []
    while len(picked) < n and any(groups.values()):
        for name in order:
            while groups[name]:
                c = groups[name].pop()
                if taken[c.contract_id] < rule.cap_per_contract:
                    taken[c.contract_id] += 1
                    picked.append(c)
                    break
            if len(picked) == n:
                break
    return picked
