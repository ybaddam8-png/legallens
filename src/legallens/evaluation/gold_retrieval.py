"""Retrieval gold: corpus section listing and validation. Never calls a retriever.

Messages carry row ids and counts only, never query text.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from legallens.config.settings import ROOT
from legallens.domain.errors import GoldRetrievalError
from legallens.domain.regs import RegChunk

SCHEMA = ROOT / "data" / "gold" / "schema" / "retrieval_queries.schema.json"
SectionKey = tuple[str, str]


@dataclass(frozen=True)
class GoldQuery:
    id: str
    query: str = field(repr=False)
    sections: frozenset[SectionKey]


def corpus_sections(chunks: Sequence[RegChunk]) -> list[tuple[str, str, str]]:
    """Distinct (act, section, heading) in corpus order."""
    seen: dict[SectionKey, str] = {}
    for c in chunks:
        seen.setdefault((c.act, c.section), c.heading)
    return [(act, sec, heading) for (act, sec), heading in seen.items()]


def parse_rows(text: str) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(text.splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise GoldRetrievalError(f"line {n} is not valid JSON") from None
    return rows


def _norm(query: str) -> str:
    return " ".join(query.lower().split())


def check_gold(
    rows: Sequence[dict[str, Any]], chunks: Sequence[RegChunk], corpus_hash: str
) -> list[str]:
    """Every problem found, as short messages naming row ids."""
    validator = Draft202012Validator(json.loads(SCHEMA.read_text()))
    known = {(c.act, c.section) for c in chunks}
    problems: list[str] = []
    ids: set[str] = set()
    queries: dict[str, str] = {}
    for n, row in enumerate(rows, start=1):
        rid = str(row.get("id", f"row {n}")) if isinstance(row, dict) else f"row {n}"
        if not isinstance(row, dict) or not validator.is_valid(row):
            problems.append(f"{rid}: fails the schema")
            continue
        if rid in ids:
            problems.append(f"{rid}: duplicate id")
        ids.add(rid)
        key = _norm(row["query"])
        if key in queries:
            problems.append(f"{rid}: same query as {queries[key]}")
        queries.setdefault(key, rid)
        if row["corpus_sha256"] != corpus_hash:
            problems.append(f"{rid}: corpus_sha256 differs from the current corpus {corpus_hash}")
        unknown = [s for s in row["relevant_sections"] if (s["act"], s["section"]) not in known]
        if unknown:
            problems.append(f"{rid}: {len(unknown)} relevant section(s) not in the corpus")
    return problems


def _sections(row: dict[str, Any]) -> frozenset[SectionKey]:
    return frozenset((s["act"], s["section"]) for s in row["relevant_sections"])


def read_gold(
    path: Path, chunks: Sequence[RegChunk], corpus_hash: str
) -> tuple[list[GoldQuery], int]:
    """(queries used for metrics, smoke_only rows skipped). Raises on any problem."""
    if not path.is_file():
        raise GoldRetrievalError(f"{path.name} is missing; write the gold queries first")
    rows = parse_rows(path.read_text())
    if not rows:
        raise GoldRetrievalError(f"{path.name} holds no queries")
    problems = check_gold(rows, chunks, corpus_hash)
    if problems:
        raise GoldRetrievalError(f"{path.name}: {len(problems)} problem(s): " + "; ".join(problems))
    used = [r for r in rows if not r.get("smoke_only")]
    if not used:
        raise GoldRetrievalError(f"{path.name} holds only smoke_only queries")
    queries = [GoldQuery(r["id"], r["query"], _sections(r)) for r in used]
    return queries, len(rows) - len(used)
