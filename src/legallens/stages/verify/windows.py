"""Evidence windows: whole sentences packed up to a word budget, one sentence of overlap."""

import math
import re
from collections.abc import Sequence
from typing import NamedTuple

_SENTENCE_END = re.compile(r"(?<=[.;?!])\s+(?=[A-Z(\[\"'0-9])")

MAX_PAIR_WORDPIECES = 512
SPECIAL_TOKENS = 3
CLAIM_RESERVE = 96


class RatioStats(NamedTuple):
    n: int
    aggregate: float
    mean: float
    p95: float
    p99: float
    max: float


def split_sentences(text: str) -> tuple[str, ...]:
    flat = " ".join(text.split())
    return tuple(s for s in _SENTENCE_END.split(flat) if s)


def make_windows(text: str, window_words: int) -> tuple[str, ...]:
    """Greedy windows of whole sentences, each at most `window_words` words.

    A sentence longer than the budget is its own window. The last sentence of a window opens the
    next one unless that pair would exceed the budget. Nothing is dropped.
    """
    if window_words < 1:
        raise ValueError("window_words must be positive")
    sents = split_sentences(text)
    sizes = [len(s.split()) for s in sents]
    out: list[str] = []
    i = 0
    while i < len(sents):
        j, total = i, 0
        while j < len(sents) and (j == i or total + sizes[j] <= window_words):
            total += sizes[j]
            j += 1
        out.append(" ".join(sents[i:j]))
        overlap = j < len(sents) and j - i >= 2 and sizes[j - 1] + sizes[j] <= window_words
        i = j - 1 if overlap else j
    return tuple(out)


def ratio_stats(pieces: Sequence[int], words: Sequence[int]) -> RatioStats:
    """Wordpiece/whitespace-word ratio over texts; texts with no words are ignored."""
    pairs = [(p, w) for p, w in zip(pieces, words, strict=True) if w > 0]
    if not pairs:
        raise ValueError("no texts with words to measure")
    ratios = sorted(p / w for p, w in pairs)

    def pct(q: float) -> float:
        return ratios[min(len(ratios) - 1, math.ceil(q * len(ratios)) - 1)]

    return RatioStats(
        len(pairs),
        sum(p for p, _ in pairs) / sum(w for _, w in pairs),
        sum(ratios) / len(ratios),
        pct(0.95),
        pct(0.99),
        ratios[-1],
    )


def window_words_for(ratio: float) -> int:
    """Words per window so that, at `ratio`, the premise fits beside the reserved claim budget."""
    budget = MAX_PAIR_WORDPIECES - SPECIAL_TOKENS - CLAIM_RESERVE
    return max(1, math.floor(budget / ratio))
