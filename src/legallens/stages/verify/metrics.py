"""Verifier metrics. Gold is supported/unsupported (skips are removed before scoring);
predictions are supported/unsupported/abstain. Abstain is never a positive "unsupported" call,
so a gold-unsupported claim that gets abstain is a recall miss."""

from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

GOLD = ("supported", "unsupported")
PRED = ("supported", "unsupported", "abstain")


class Prf(NamedTuple):
    precision: float
    recall: float
    f1: float


def confusion(golds: Sequence[str], preds: Sequence[str]) -> dict[str, dict[str, int]]:
    """matrix[gold][pred]; rows are gold labels, columns predictions."""
    if len(golds) != len(preds):
        raise ValueError("golds and preds differ in length")
    count = Counter(zip(golds, preds, strict=True))
    return {g: {p: count[(g, p)] for p in PRED} for g in GOLD}


def accuracy(golds: Sequence[str], preds: Sequence[str]) -> float:
    """Abstain is never correct: gold has no abstain class."""
    return sum(g == p for g, p in zip(golds, preds, strict=True)) / len(golds) if golds else 0.0


def unsupported_prf(golds: Sequence[str], preds: Sequence[str]) -> Prf:
    m = confusion(golds, preds)
    tp = m["unsupported"]["unsupported"]
    called = tp + m["supported"]["unsupported"]
    gold_pos = sum(m["unsupported"].values())
    precision = tp / called if called else 0.0
    recall = tp / gold_pos if gold_pos else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Prf(precision, recall, f1)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of two raters over the same items. Raises when it is undefined."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two equal-length, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if expected == 1:
        raise ValueError("kappa is undefined: both raters used a single identical label")
    return (observed - expected) / (1 - expected)
