import ast
from collections.abc import Callable
from pathlib import Path

import pytest

from legallens.domain.regs import RegChunk
from tests.fixtures.cuad import ROOT, load_script
from tests.fixtures.regs import ACT
from tests.fixtures.retrieval import make_chunk

au = load_script("author_retrieval_queries")
CHUNKS = [make_chunk(f"s{n}-0", section=str(n), ordinal=0) for n in range(1, 4)]
HASH = "d" * 64


def scripted(*answers: str) -> Callable[[str], str]:
    it = iter(answers)
    return lambda prompt: next(it, "q")


def run(path: Path, *answers: str, chunks: list[RegChunk] = CHUNKS, digest: str = HASH) -> int:
    return au.author(path, chunks, digest, "yashwanth", scripted(*answers))


def test_appends_valid_records_with_ids_sections_hash_and_annotator(tmp_path: Path) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "first words", "1, 3", "y", "second words", "2", "y")
    rows = au.read_rows(gold)
    assert [r["id"] for r in rows] == ["rq-001", "rq-002"]
    assert rows[0]["relevant_sections"] == [{"act": ACT, "section": "1"},
                                            {"act": ACT, "section": "3"}]
    assert rows[0]["corpus_sha256"] == HASH and rows[0]["annotator"] == "yashwanth"
    assert au.problems_with(rows, None, CHUNKS, HASH) == []


def test_resume_continues_numbering_and_never_rewrites_earlier_lines(tmp_path: Path) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "one", "1", "y")
    before = gold.read_bytes()
    run(gold, "two", "2", "y")
    assert gold.read_bytes().startswith(before)
    assert [r["id"] for r in au.read_rows(gold)] == ["rq-001", "rq-002"]


def test_progress_line_is_a_count_and_never_echoes_query_text(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run(tmp_path / "g.jsonl", "secretphrase one", "1", "y", "secretphrase two", "2", "y")
    out = capsys.readouterr().out
    assert "1 records" in out and "2 records" in out and "secretphrase" not in out


def test_invalid_selection_and_declined_save_append_nothing(tmp_path: Path) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "q one", "9", "0", "1", "n", "c", "q two", "c")
    assert au.read_rows(gold) == []


def test_duplicate_query_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "Same  Words", "1", "y", "same words", "2", "y")
    assert len(au.read_rows(gold)) == 1 and "not saved" in capsys.readouterr().out


def test_changed_corpus_hash_refuses_to_append(tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "one", "1", "y")
    assert run(gold, "two", "2", "y", digest="e" * 64) == 1
    assert len(au.read_rows(gold)) == 1 and "STOP" in capsys.readouterr().out


def test_validate_prints_coverage_counts_and_zero_sections_without_query_text(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "hiddenphrase", "1, 2", "y")
    capsys.readouterr()
    assert au.validate(gold, CHUNKS, HASH) == 0
    out = capsys.readouterr().out
    assert f"{ACT} / 1: 1 queries" in out and f"{ACT} / 3: 0 queries" in out
    assert "1 section(s) with 0 queries" in out and "hiddenphrase" not in out


def test_validate_flags_a_stale_hash(tmp_path: Path) -> None:
    gold = tmp_path / "g.jsonl"
    run(gold, "one", "1", "y")
    assert au.validate(gold, CHUNKS, "e" * 64) == 1


def test_parse_choice_and_next_id() -> None:
    assert au.parse_choice("3, 1 3", 3) == [1, 3]
    assert [au.parse_choice(t, 3) for t in ("", "4", "0", "a")] == [None] * 4
    assert au.next_id([]) == "rq-001" and au.next_id([{"id": "rq-009"}, {"id": "x"}]) == "rq-010"


def test_helper_never_imports_a_retriever_or_model() -> None:
    tree = ast.parse((ROOT / "scripts/author_retrieval_queries.py").read_text())
    names = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    names += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    banned = ("pipeline", "adapters", "retrieval_eval", "stages.retrieve", "llm", "nli", "embed",
              "rerank", "faiss", "torch", "transformers")
    assert not [n for n in names if any(b in n for b in banned)]
