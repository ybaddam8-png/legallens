"""Chunk one RegSection without crossing section boundaries.

Tokens are whitespace tokens, which undercount model wordpieces (see TODO.md).
"""

import re

from legallens.domain.regs import RegChunk, RegSection

_TOKEN = re.compile(r"\S+")
# Same boundary rule as stages/segment, duplicated because stage-to-stage imports are banned
# by the independence contract; proposed follow-up: move the splitter to domain and share it.
_SENTENCE_END = re.compile(r"(?<=[.;?!])\s+(?=[A-Z(\[\"'0-9])")


def _count(text: str, start: int, end: int) -> int:
    return len(_TOKEN.findall(text, start, end))


def _sentences(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    current = 0
    for match in _SENTENCE_END.finditer(text):
        out.append((current, match.start()))
        current = match.end()
    out.append((current, len(text)))
    return out


def _hard_windows(text: str, start: int, end: int, max_tokens: int) -> list[tuple[int, int]]:
    spans = [(match.start(), match.end()) for match in _TOKEN.finditer(text, start, end)]
    windows: list[tuple[int, int]] = []
    for i in range(0, len(spans), max_tokens):
        window = spans[i : i + max_tokens]
        windows.append((window[0][0], window[-1][1]))
    return windows


def _pack(text: str, sentences: list[tuple[int, int]], max_tokens: int) -> list[tuple[int, int]]:
    """Greedily pack whole sentences into the fewest ordered chunks."""
    out: list[tuple[int, int]] = []
    i = 0
    while i < len(sentences):
        start, end = sentences[i]
        size = _count(text, start, end)
        if size > max_tokens:
            out += _hard_windows(text, start, end, max_tokens)
            i += 1
            continue
        tokens, j = size, i + 1
        while j < len(sentences):
            following = _count(text, *sentences[j])
            if tokens + following > max_tokens:
                break
            tokens += following
            j += 1
        out.append((start, sentences[j - 1][1]))
        i = j
    return out


def _act_slug(act: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", act.lower()).strip("-")


def chunk_section(section: RegSection, max_tokens: int = 250) -> tuple[RegChunk, ...]:
    """One chunk when the section fits, else the fewest chunks each <= max_tokens.

    Splits only at sentence boundaries; a sentence longer than max_tokens is hard-split
    into consecutive whitespace-token windows. Tokens are whitespace tokens and undercount
    wordpieces. chunk_id is `<act-slug>-s<section>-<ordinal>`, ordinal from 0.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    text = section.text.strip()
    if _count(text, 0, len(text)) <= max_tokens:
        spans = [(0, len(text))]
    else:
        spans = _pack(text, _sentences(text), max_tokens)
    slug = _act_slug(section.act)
    return tuple(
        RegChunk(
            chunk_id=f"{slug}-s{section.section}-{ordinal}",
            act=section.act,
            section=section.section,
            heading=section.heading,
            date=section.date,
            in_force_from=section.in_force_from,
            ordinal=ordinal,
            text=text[start:end].strip(),
        )
        for ordinal, (start, end) in enumerate(spans)
    )
