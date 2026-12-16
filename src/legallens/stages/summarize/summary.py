import re

_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "twenty": "20",
    "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}
_BIG = "|".join(w for w in _WORDS if w != "one")
_ANY = "|".join(_WORDS)
# "one" alone is a pronoun too, so it only counts inside a duration such as "one (1) year".
_NUMBER = re.compile(rf"\b(\d[\d,]*(?:\.\d+)?|{_BIG})\b", re.IGNORECASE)
_DURATION = re.compile(
    rf"\b(?P<n>\d[\d,]*|{_ANY})(?:\s*\(\s*(?P<p>\d+)\s*\))?\s+"
    r"(?:(?:calendar|business|consecutive)\s+)?(?P<u>day|week|month|year)s?\b",
    re.IGNORECASE,
)
_LABEL = re.compile(r"^\s*(?:summary|answer)\s*:\s*", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'0-9])")


def build_prompt(template: str, clause_text: str) -> str:
    """Fill the single {clause} slot with plain replace; contract text may hold braces."""
    if template.count("{clause}") != 1:
        raise ValueError("summarize template needs exactly one {clause} slot")
    return template.replace("{clause}", clause_text)


def clean_summary(raw: str) -> str:
    """Whitespace collapsed, a leading 'Summary:' label dropped. May return an empty string."""
    return _LABEL.sub("", " ".join(raw.split()))


def sentence_count(text: str) -> int:
    return len(_SENTENCE_END.split(text)) if text else 0


def _norm(token: str) -> str:
    low = token.lower().replace(",", "")
    return _WORDS.get(low, low)


def _numbers(text: str) -> set[str]:
    return {_norm(m.group()) for m in _NUMBER.finditer(text)}


def _durations(text: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for m in _DURATION.finditer(text):
        unit = m["u"].lower()
        found.add((_norm(m["n"]), unit))
        if m["p"]:
            found.add((m["p"], unit))
    return found


def check_copy(clause: str, summary: str) -> tuple[str, ...]:
    """Numbers and durations the summary states that the clause does not (empty = pass).

    Digits and number words are compared as digits ("thirty (30) days" matches "30 days").
    One-directional on purpose: a summary may omit numbers but must not invent them.
    """
    in_clause, durations = _numbers(clause), _durations(clause)
    bad = sorted(n for n in _numbers(summary) if n not in in_clause)
    bad += sorted(f"{n} {u}" for n, u in _durations(summary) if (n, u) not in durations)
    return tuple(bad)
