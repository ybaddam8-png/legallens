"""Validate a retrieval gold file: schema, labels exist in the corpus, no duplicate ids or
queries, corpus_sha256 equals the current corpus. Prints row ids and counts, never query text."""

import argparse
import sys
from pathlib import Path

from legallens.config.settings import ROOT, load_settings
from legallens.domain.errors import GoldRetrievalError
from legallens.evaluation.gold_retrieval import check_gold, parse_rows
from legallens.stages.corpus.load import corpus_sha256, load_chunks


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "data" / "gold" / "retrieval_queries.jsonl"
    p.add_argument("gold", type=Path, nargs="?", default=default)
    args = p.parse_args()
    settings = load_settings()
    try:
        if not args.gold.is_file():
            raise GoldRetrievalError(f"{args.gold.name} is missing")
        rows = parse_rows(args.gold.read_text())
        problems = check_gold(
            rows, load_chunks(settings.regs_chunks_path), corpus_sha256(settings.regs_chunks_path)
        )
    except GoldRetrievalError as exc:
        print(f"STOP: {exc}")
        return 1
    for line in problems:
        print(line)
    print(f"{len(rows)} rows, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
