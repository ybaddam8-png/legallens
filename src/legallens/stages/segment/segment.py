import re
from typing import NamedTuple

from legallens.domain.models import Clause, Span

MIN_TOKENS = 15
MAX_TOKENS = 350
OVERLAP = 50
STRIDE = MAX_TOKENS - OVERLAP

_NUMBERING = re.compile(
    r"(?:(?:Article|Section|ARTICLE|SECTION)\s+[0-9IVXLC]+(?:\.\d+)*"
    r"|\d+(?:\.\d+)+|\d+[.)]|\([a-zA-Z]{1,4}\)|\(\d{1,2}\)|[A-Z][.)])(?=\s|$)"
)
_SENTENCE_END = re.compile(r"(?<=[.;?!])\s+(?=[A-Z(\[\"'0-9])")
_TOKEN = re.compile(r"\S+")
_LINE = re.compile(r"[^\n]+")


class _Piece(NamedTuple):
    start: int
    end: int
    heading_only: bool


def _count(text: str, start: int, end: int) -> int:
    return len(_TOKEN.findall(text, start, end))


def _is_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return (
        len(letters) >= 3
        and not any(c.islower() for c in letters)
        and len(line.split()) <= 12
        and line[-1] not in ".,;"
    )


def _pieces(text: str) -> list[_Piece]:
    """Cut at blank lines, and at numbered or all-caps heading lines that start a new unit.

    CUAD is hard-wrapped, so a single newline is whitespace; a numbered or heading line only
    starts a piece after sentence-final punctuation or after a heading.
    """
    starts: list[int] = []
    heads: list[bool] = []
    prev_end, prev_line, prev_head = 0, "", False
    for m in _LINE.finditer(text):
        line = m.group()
        head = _is_heading(line)
        blank_before = not starts or text.count("\n", prev_end, m.start()) >= 2
        terminal = prev_line[-1:] in {".", ";", ":", "!", "?", '"'}
        guard = terminal or (prev_head and not head)
        if blank_before or (guard and (head or _NUMBERING.match(line))):
            starts.append(m.start())
            heads.append(head)
        else:
            heads[-1] = heads[-1] and head
        prev_end, prev_line, prev_head = m.end(), line, head
    ends = [*starts[1:], len(text)] if starts else []
    return [_Piece(s, e, h) for s, e, h in zip(starts, ends, heads, strict=True)]


def _merge(text: str, pieces: list[_Piece]) -> list[tuple[int, int]]:
    """Fragments under MIN_TOKENS join the previous segment; a heading-only one joins the next."""
    merged: list[list[int]] = []
    head: int | None = None
    for start, end, heading_only in pieces:
        if heading_only:
            head = start if head is None else head
            if end == len(text):  # trailing heading with no body
                if merged:
                    merged[-1][1] = end
                else:
                    merged.append([head, end])
                head = None
            continue
        if head is not None:
            merged.append([head, end])
            head = None
        elif merged and _count(text, start, end) < MIN_TOKENS:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    if len(merged) > 1 and _count(text, *merged[0]) < MIN_TOKENS:  # no previous: join the next
        merged[1][0] = merged[0][0]
        del merged[0]
    return [(s, e) for s, e in merged]


def _sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    out, cur = [], start
    for m in _SENTENCE_END.finditer(text, start, end):
        out.append((cur, m.start()))
        cur = m.end()
    return [*out, (cur, end)]


def _hard_windows(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans = [(m.start(), m.end()) for m in _TOKEN.finditer(text, start, end)]
    out, i = [], 0
    while True:
        j = min(i + MAX_TOKENS, len(spans))
        out.append((spans[i][0], spans[j - 1][1]))
        if j == len(spans):
            return out
        i += STRIDE


def _next_start(sizes: list[int], a: int, b: int, overlap: int) -> int:
    """First sentence of the next window: trailing sentences of this one up to `overlap` tokens."""
    nxt, acc = b, 0
    while nxt - 1 > a:
        size = sizes[nxt - 1]
        if acc + size > overlap or acc + size + sizes[b] > MAX_TOKENS:
            break
        nxt -= 1
        acc += size
    return nxt


def _pack(text: str, sents: list[tuple[int, int]], overlap: int) -> list[tuple[int, int]]:
    sizes = [_count(text, s, e) for s, e in sents]
    out: list[tuple[int, int]] = []
    a = 0
    while a < len(sents):
        if sizes[a] > MAX_TOKENS:
            out += _hard_windows(text, *sents[a])
            a += 1
            continue
        b, acc = a, 0
        while b < len(sents) and acc + sizes[b] <= MAX_TOKENS:
            acc += sizes[b]
            b += 1
        out.append((sents[a][0], sents[b - 1][1]))
        a = len(sents) if b == len(sents) else _next_start(sizes, a, b, overlap)
    return out


def segment(text: str) -> tuple[Clause, ...]:
    """F2 over canonical text; clause spans are canonical offsets.

    ponytail: tokens are whitespace tokens; they undercount model wordpieces (see TODO.md).
    """
    pieces = _pieces(text)
    overlap = 0 if len(pieces) > 1 else OVERLAP  # no structure at all: sliding sentence windows
    spans: list[tuple[int, int]] = []
    for start, end in _merge(text, pieces):
        if _count(text, start, end) <= MAX_TOKENS:
            spans.append((start, end))
        else:
            spans += _pack(text, _sentences(text, start, end), overlap)
    clauses: list[Clause] = []
    for start, end in spans:
        chunk = text[start:end]
        lead = len(chunk) - len(chunk.lstrip())
        span = Span(start=start + lead, end=end - (len(chunk) - len(chunk.rstrip())))
        body = text[span.start : span.end]
        clauses.append(Clause(id=f"c{len(clauses):04d}", span=span, text=body))
    return tuple(clauses)
