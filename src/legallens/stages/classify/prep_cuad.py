import random
import re
from typing import Any

from legallens.domain.models import Clause, NormalizedText, Span

MIN_OVERLAP = 0.5
ZERO_RATIO = 3
_CATEGORY = re.compile(r'related to "(.+?)" that should be reviewed')

# category -> [(start, length)] answer spans, offsets into the RAW context
Answers = dict[str, list[tuple[int, int]]]


def category_of(question: str) -> str:
    match = _CATEGORY.search(question)
    if match is None:
        raise ValueError("not a CUAD category question")
    return match.group(1)


def _overlap(start: int, length: int, clause: Span) -> int:
    return max(0, min(start + length, clause.end) - max(start, clause.start))


def label_clauses(
    norm: NormalizedText, clauses: tuple[Clause, ...], answers: Answers, categories: list[str]
) -> tuple[list[list[int]], list[tuple[str, bool]]]:
    """Multi-hot label per clause, plus (category, matched) per answer span.

    A clause gets a category when an answer span overlaps its raw span by at least
    MIN_OVERLAP of the answer span's length. `matched` is False when no clause got the answer.
    """
    column = {name: i for i, name in enumerate(categories)}
    raw_spans = [norm.to_raw(c.span) for c in clauses]
    labels = [[0] * len(categories) for _ in clauses]
    outcomes: list[tuple[str, bool]] = []
    for category, spans in answers.items():
        for start, length in spans:
            if length <= 0:
                continue
            hits = [
                i for i, raw in enumerate(raw_spans)
                if _overlap(start, length, raw) >= MIN_OVERLAP * length
            ]
            for i in hits:
                labels[i][column[category]] = 1
            outcomes.append((category, bool(hits)))
    return labels, outcomes


def downsample_zero(
    rows: list[dict[str, Any]], seed: int, ratio: int = ZERO_RATIO
) -> list[dict[str, Any]]:
    """Keep every positive row; sample all-zero rows down to `ratio` per positive, seeded.

    Train only. Baseline and transformer training reuse this with settings.random_seed.
    """
    zeros = [i for i, r in enumerate(rows) if not any(r["labels"])]
    positives = len(rows) - len(zeros)
    keep = set(random.Random(seed).sample(zeros, min(len(zeros), ratio * positives)))
    return [r for i, r in enumerate(rows) if i in keep or any(r["labels"])]
