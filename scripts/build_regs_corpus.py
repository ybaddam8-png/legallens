"""Build chunks.jsonl from data/regs/*.jsonl. Script does IO; stages/corpus stays pure.

Prints only per-act counts and the chunks.jsonl sha256; never prints section text.
"""

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from legallens.config.settings import load_settings
from legallens.domain.errors import RegCorpusError, RegParseError
from legallens.domain.regs import RegChunk, RegSection
from legallens.stages.corpus.chunk import chunk_section
from legallens.stages.corpus.parse import parse_reg_line

SETTINGS = load_settings()
REGS_DIR = SETTINGS.regs_dir
CHUNKS_PATH = SETTINGS.regs_chunks_path
MAX_TOKENS = SETTINGS.regs_max_tokens
_SECTION_NUMBER = re.compile(r"^(\d+)(.*)$")


def _read_file(path: Path) -> list[RegSection]:
    sections: list[RegSection] = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw: Any = json.loads(line)
        except json.JSONDecodeError:
            raise RegParseError(f"{path.name} line {line_no}: invalid JSON") from None
        if not isinstance(raw, dict):
            raise RegParseError(f"{path.name} line {line_no}: expected a JSON object")
        sections.append(parse_reg_line(raw, line_no, source=path.name))
    return sections


def _collect(files: list[Path]) -> dict[tuple[str, str], RegSection]:
    sections: dict[tuple[str, str], RegSection] = {}
    for path in files:
        for section in _read_file(path):
            key = (section.act, section.section)
            if key in sections:
                raise RegCorpusError(
                    f"duplicate (act, section): {section.act!r} section {section.section!r}"
                )
            sections[key] = section
    return sections


def _section_key(section: str) -> tuple[int, str, str]:
    match = _SECTION_NUMBER.match(section)
    if match is None:
        return (sys.maxsize, section.lower(), section)
    return (int(match.group(1)), match.group(2).lower(), section)


def _build(sections: dict[tuple[str, str], RegSection]) -> list[RegChunk]:
    chunks = [
        chunk for section in sections.values() for chunk in chunk_section(section, MAX_TOKENS)
    ]
    chunks.sort(key=lambda chunk: (chunk.act, _section_key(chunk.section), chunk.ordinal))
    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise RegCorpusError(f"duplicate chunk_id: {chunk.chunk_id!r}")
        seen.add(chunk.chunk_id)
    return chunks


def _write(chunks: list[RegChunk]) -> str:
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(chunk.model_dump(mode="json"), sort_keys=True) for chunk in chunks]
    CHUNKS_PATH.write_text("\n".join(lines) + "\n")
    return hashlib.sha256(CHUNKS_PATH.read_bytes()).hexdigest()


def main() -> int:
    chunks_file = CHUNKS_PATH.resolve()
    files = sorted(path for path in REGS_DIR.glob("*.jsonl") if path.resolve() != chunks_file)
    if not files:
        raise RegCorpusError(f"no input *.jsonl files in {REGS_DIR}")
    sections = _collect(files)
    chunks = _build(sections)
    digest = _write(chunks)
    print(f"chunks sha256: {digest}")
    for act in sorted({section.act for section in sections.values()}):
        n_sections = sum(section.act == act for section in sections.values())
        n_chunks = sum(chunk.act == act for chunk in chunks)
        print(f"{act}: {n_sections} sections, {n_chunks} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
