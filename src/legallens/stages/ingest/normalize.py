import unicodedata
from collections.abc import Iterator

from legallens.domain.models import NormalizedText

_PUNCT = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}
)
_DROP = frozenset("­​‌‍⁠﻿")
_NEWLINES = frozenset("\n\x0b\x0c  ")


def _chars(raw: str) -> Iterator[tuple[str, int]]:
    """Yield (char, raw index); whitespace becomes ' ' or '\\n', NFKC runs per char."""
    for i, ch in enumerate(raw):
        if ch in _DROP or (ch == "\r" and raw[i + 1 : i + 2] == "\n"):
            continue
        for c in unicodedata.normalize("NFKC", ch).translate(_PUNCT):
            if c in _NEWLINES or c == "\r":
                yield "\n", i
            elif c.isspace():
                yield " ", i
            elif unicodedata.category(c) != "Cc":
                yield c, i


def _gap(newlines: int) -> str:
    return "\n" * min(newlines, 2) if newlines else " "


def normalize_text(raw: str) -> NormalizedText:
    """The one normalizer every source (PDF, DOCX, TXT, OCR) passes through.

    Whitespace runs collapse to ' ', '\\n' or '\\n\\n' and map to the run's first raw char;
    leading and trailing whitespace is dropped.
    """
    out: list[str] = []
    offsets: list[int] = []
    run_start, newlines = -1, 0
    for c, i in _chars(raw):
        if c in " \n":
            run_start = i if run_start < 0 else run_start
            newlines += c == "\n"
            continue
        if run_start >= 0 and out:
            gap = _gap(newlines)
            out.append(gap)
            offsets.extend([run_start] * len(gap))
        run_start, newlines = -1, 0
        out.append(c)
        offsets.append(i)
    return NormalizedText(text="".join(out), offsets=tuple(offsets))
