"""Print act, section and heading of every corpus section, plus the corpus hash.

Reads data/regs/chunks.jsonl only. It never calls the retriever, so gold labels written from
this list are not biased by what retrieval returns. Use the hash as `corpus_sha256` in gold rows.
"""

import sys

from legallens.config.settings import load_settings
from legallens.evaluation.gold_retrieval import corpus_sections
from legallens.stages.corpus.load import corpus_sha256, load_chunks


def main() -> int:
    path = load_settings().regs_chunks_path
    print(f"# corpus_sha256 {corpus_sha256(path)}")
    for act, section, heading in corpus_sections(load_chunks(path)):
        print(f"{act}\t{section}\t{heading}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
