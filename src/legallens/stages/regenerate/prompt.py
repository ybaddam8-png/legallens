import re
from collections.abc import Sequence

_SLOT = re.compile(r"\{(clause|summary|claims)\}")
SLOTS = ("clause", "summary", "claims")


def format_claims(claims: Sequence[str]) -> str:
    return "\n".join(f"- {c}" for c in claims)


def build_prompt(template: str, clause: str, summary: str, claims: Sequence[str]) -> str:
    """Fill the three slots in one pass, so braces inside contract text are never re-expanded."""
    for slot in SLOTS:
        if template.count("{" + slot + "}") != 1:
            raise ValueError(f"regenerate template needs exactly one {{{slot}}} slot")
    fill = {"clause": clause, "summary": summary, "claims": format_claims(claims)}
    return _SLOT.sub(lambda m: fill[m.group(1)], template)
