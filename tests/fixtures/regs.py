"""Clearly fake statute lines for corpus tests. No real statutory text."""

from typing import Any

ACT = "TEST ACT"
OTHER_ACT = "OTHER TEST ACT"

SHORT_TEXT = "Lorem test sentence one. Lorem test sentence two. Lorem test sentence three."
LONG_TEXT = " ".join(f"Lorem test sentence {i}." for i in range(120))
OVERSIZE_TEXT = "Lorem " + " ".join(f"token{i}" for i in range(600)) + "."


def reg_line(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "act": ACT,
        "section": "12",
        "heading": "Test heading",
        "date": "2020-01-01",
        "in_force_from": "2020-02-01",
        "text": SHORT_TEXT,
    }
    row.update(overrides)
    return row
