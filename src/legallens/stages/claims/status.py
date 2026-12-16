import random
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from legallens.stages.claims.records import PoolRow, Split

DEV_UNSUPPORTED_TARGET = 40
GOLD_TARGET = 200


class Counts(NamedTuple):
    supported: int
    unsupported: int
    skip: int
    unlabeled: int


def make_subset(pool: Sequence[PoolRow], n: int, seed: int) -> dict[Split, list[str]]:
    """n claim ids drawn proportionally to dev and eval size. Uses no label information."""
    ids: dict[Split, list[str]] = {
        "dev": sorted(r.claim_id for r in pool if r.split == "dev"),
        "eval": sorted(r.claim_id for r in pool if r.split == "eval"),
    }
    if not 0 < n <= len(pool):
        raise ValueError("subset size must be between 1 and the pool size")
    n_dev = min(len(ids["dev"]), round(n * len(ids["dev"]) / len(pool)))
    rng = random.Random(seed)
    return {
        "dev": sorted(rng.sample(ids["dev"], n_dev)),
        "eval": sorted(rng.sample(ids["eval"], n - n_dev)),
    }


def merge_labels(per_annotator: Mapping[str, Mapping[str, str]]) -> tuple[dict[str, str], int]:
    """One label per claim: the alphabetically first annotator who answered it.

    Also returns how many claims two annotators answered differently (counts only).
    """
    merged: dict[str, str] = {}
    disputed: set[str] = set()
    for name in sorted(per_annotator):
        for cid, label in per_annotator[name].items():
            if cid in merged and merged[cid] != label:
                disputed.add(cid)
            merged.setdefault(cid, label)
    return merged, len(disputed)


def split_counts(pool: Sequence[PoolRow], labels: Mapping[str, str]) -> dict[Split, Counts]:
    out: dict[Split, Counts] = {}
    for split in ("dev", "eval"):
        got = [labels.get(r.claim_id) for r in pool if r.split == split]
        out[split] = Counts(
            got.count("supported"), got.count("unsupported"), got.count("skip"), got.count(None)
        )
    return out


def unsupported_still_needed(dev: Counts) -> int:
    return max(0, DEV_UNSUPPORTED_TARGET - dev.unsupported)


def skip_rate(counts: Counts) -> float:
    labeled = counts.supported + counts.unsupported + counts.skip
    return counts.skip / labeled if labeled else 0.0
