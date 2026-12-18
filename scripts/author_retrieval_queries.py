"""Author retrieval gold queries by hand: type a query, pick its relevant sections by number.

Blind by design: reads data/regs/chunks.jsonl only and never imports a retriever, index,
embedding model, reranker, NLI model, LLM client or cache, and never shows retrieval results.
Records are only appended (schema-valid, current corpus_sha256); earlier lines are never edited.
Free-text query form. Console output holds counts and row ids, never earlier query text.

--validate   check the file and print per-section coverage as counts
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from legallens.config.settings import ROOT, load_settings
from legallens.domain.errors import GoldRetrievalError
from legallens.domain.regs import RegChunk
from legallens.evaluation.gold_retrieval import check_gold, corpus_sections, parse_rows
from legallens.stages.corpus.load import corpus_sha256, load_chunks

GOLD = ROOT / "data" / "gold" / "retrieval_queries.jsonl"
ID_NUM = re.compile(r"^rq-(\d+)$")
Section = tuple[str, str, str]


def next_id(rows: list[dict[str, Any]]) -> str:
    nums = [int(m.group(1)) for r in rows if (m := ID_NUM.match(str(r.get("id", ""))))]
    return f"rq-{max(nums, default=0) + 1:03d}"


def parse_choice(text: str, count: int) -> list[int] | None:
    """1-based numbers split on commas or spaces; None if empty, out of range or not numbers."""
    parts = [p for p in re.split(r"[,\s]+", text.strip()) if p]
    if not parts or not all(p.isdigit() and 1 <= int(p) <= count for p in parts):
        return None
    return sorted({int(p) for p in parts})


def build_record(rid: str, query: str, picked: list[Section], corpus_hash: str, who: str
                 ) -> dict[str, Any]:
    return {"id": rid, "query": query, "annotator": who, "corpus_sha256": corpus_hash,
            "relevant_sections": [{"act": a, "section": s} for a, s, _ in picked]}


def problems_with(rows: list[dict[str, Any]], record: dict[str, Any] | None,
                  chunks: list[RegChunk], corpus_hash: str) -> list[str]:
    """Every problem of the file plus the candidate record; a changed corpus hash is named first."""
    if rows and rows[0].get("corpus_sha256") != corpus_hash:
        return ["corpus changed since the first record: corpus_sha256 differs"]
    return check_gold(rows + ([record] if record else []), chunks, corpus_hash)


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def coverage(rows: list[dict[str, Any]], sections: list[Section]) -> list[str]:
    count = {(a, s): 0 for a, s, _ in sections}
    for r in rows:
        for sec in r["relevant_sections"]:
            count[(sec["act"], sec["section"])] += 1
    lines = [f"{a} / {s}: {n} queries" for (a, s), n in count.items()]
    return lines + [f"{sum(n == 0 for n in count.values())} section(s) with 0 queries"]


def read_rows(path: Path) -> list[dict[str, Any]]:
    return parse_rows(path.read_text()) if path.is_file() else []


def validate(path: Path, chunks: list[RegChunk], corpus_hash: str) -> int:
    rows = read_rows(path)
    problems = problems_with(rows, None, chunks, corpus_hash)
    print("\n".join(problems))
    if not problems:
        print("\n".join(coverage(rows, corpus_sections(chunks))))
    print(f"{len(rows)} records, {len(problems)} problem(s)")
    return 1 if problems else 0


def choose(ask: Callable[[str], str], sections: list[Section]) -> list[Section] | None:
    """Section numbers for one query; None means the query is dropped."""
    while True:
        reply = ask("sections (numbers, c = drop this query): ")
        if reply.strip().lower() == "c":
            return None
        picks = parse_choice(reply, len(sections))
        if picks is None:
            print("invalid selection")
            continue
        chosen = [sections[i - 1] for i in picks]
        print("\n".join(f"  {a} / {s}" for a, s, _ in chosen))
        if ask("save? [y/n]: ").strip().lower() == "y":
            return chosen


def author(path: Path, chunks: list[RegChunk], corpus_hash: str, who: str,
           ask: Callable[[str], str]) -> int:
    sections = corpus_sections(chunks)
    rows = read_rows(path)
    problems = problems_with(rows, None, chunks, corpus_hash)
    if problems:
        print("STOP: file has problems; fix them first (--validate)")
        return 1
    print("\n".join(f"{i}\t{a}\t{s}\t{h}" for i, (a, s, h) in enumerate(sections, start=1)))
    while (query := ask("query (q = quit): ").strip()) != "q":
        picked = choose(ask, sections) if query else None
        if picked is None:
            continue
        record = build_record(next_id(rows), query, picked, corpus_hash, who)
        problems = problems_with(rows, record, chunks, corpus_hash)
        if problems:
            print("not saved: " + "; ".join(problems))
            continue
        append_record(path, record)
        rows.append(record)
        print(f"{len(rows)} records")
    return 0


def ask_input(prompt: str) -> str:
    try:
        return input(prompt)
    except EOFError:
        return "q"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, default=GOLD)
    p.add_argument("--annotator", default="yashwanth")
    p.add_argument("--validate", action="store_true")
    args = p.parse_args(argv)
    chunks_path = load_settings().regs_chunks_path
    try:
        chunks, digest = load_chunks(chunks_path), corpus_sha256(chunks_path)
        if args.validate:
            return validate(args.gold, chunks, digest)
        return author(args.gold, chunks, digest, args.annotator, ask_input)
    except (GoldRetrievalError, FileNotFoundError) as exc:
        print(f"STOP: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
