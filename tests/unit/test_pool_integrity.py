from pathlib import Path

import pytest

from legallens.domain.errors import PoolIntegrityError
from legallens.evaluation.gold_pool import freeze_pool, load_pool, read_labels, write_labels
from legallens.stages.claims.labeling import Answer, label_rows
from legallens.stages.claims.pool import freeze_lines, history_line, verify_pool
from tests.fixtures.claim_pool import pool_row


def _paths(tmp_path: Path) -> tuple[Path, Path]:
    return tmp_path / "claim_pool.jsonl", tmp_path / "claim_pool.sha256"


def test_history_verifies_the_whole_file_and_each_recorded_prefix() -> None:
    first = b"row1\n"
    second = first + b"row2\n"
    text = history_line(first, 1) + "\n" + history_line(second, 2) + "\n"
    sha, known = verify_pool(second, text)
    assert sha == text.splitlines()[-1].split()[0]
    assert len(known) == 2


@pytest.mark.parametrize("data", [b"rowX\nrow2\n", b"row1\nrow2\nextra\n", b"row1\n"])
def test_tampered_or_truncated_pool_is_refused(data: bytes) -> None:
    text = history_line(b"row1\n", 1) + "\n" + history_line(b"row1\nrow2\n", 2) + "\n"
    with pytest.raises(PoolIntegrityError):
        verify_pool(data, text)


def test_empty_or_malformed_history_is_refused() -> None:
    for text in ("", "only-one-column\n"):
        with pytest.raises(PoolIntegrityError):
            verify_pool(b"x", text)


def test_freeze_appends_only_new_rows_and_keeps_old_hashes_valid(tmp_path: Path) -> None:
    pool_path, sha_path = _paths(tmp_path)
    a, b, c = (pool_row(f"cl-{i}") for i in "abc")
    assert freeze_pool(pool_path, sha_path, [a, b]).total == 2
    first = load_pool(pool_path, sha_path)
    frozen = freeze_pool(pool_path, sha_path, [a, b, c])
    assert (frozen.added, frozen.total) == (1, 3)
    second = load_pool(pool_path, sha_path)
    assert first.sha256 != second.sha256
    assert first.sha256 in second.known
    assert [r.claim_id for r in second.rows] == ["cl-a", "cl-b", "cl-c"]
    assert freeze_pool(pool_path, sha_path, [a, b, c]).added == 0
    assert load_pool(pool_path, sha_path).sha256 == second.sha256


def test_freeze_refuses_when_a_frozen_row_would_change(tmp_path: Path) -> None:
    pool_path, sha_path = _paths(tmp_path)
    freeze_pool(pool_path, sha_path, [pool_row("cl-a"), pool_row("cl-b")])
    with pytest.raises(PoolIntegrityError, match="differ"):
        freeze_pool(pool_path, sha_path, [pool_row("cl-a", claim_text="changed")])
    with pytest.raises(PoolIntegrityError):
        freeze_lines(["x"], ["y"])


def test_loading_refuses_a_hand_edited_pool(tmp_path: Path) -> None:
    pool_path, sha_path = _paths(tmp_path)
    freeze_pool(pool_path, sha_path, [pool_row("cl-a")])
    pool_path.write_text(pool_path.read_text().replace("CLAIM-TEXT", "EDITED"))
    with pytest.raises(PoolIntegrityError, match="does not match"):
        load_pool(pool_path, sha_path)
    sha_path.unlink()
    with pytest.raises(PoolIntegrityError, match="missing"):
        load_pool(pool_path, sha_path)


def test_label_file_must_belong_to_the_pool_and_the_annotator(tmp_path: Path) -> None:
    pool_path, sha_path = _paths(tmp_path)
    rows = [pool_row("cl-a"), pool_row("cl-b")]
    freeze_pool(pool_path, sha_path, rows)
    pool = load_pool(pool_path, sha_path)
    by_id = {r.claim_id: r for r in pool.rows}
    answers = {"cl-a": Answer("supported", "2026-12-16T10:00:00+00:00")}
    path = tmp_path / "claims_labels_ann.jsonl"
    write_labels(path, label_rows(answers, by_id, "ann", (pool.sha256, 42)))
    assert read_labels(path, pool, "ann") == answers
    assert read_labels(tmp_path / "none.jsonl", pool, "ann") == {}
    with pytest.raises(PoolIntegrityError, match="annotator"):
        read_labels(path, pool, "someone-else")
    path.write_text(path.read_text().replace(pool.sha256, "9" * 64))
    with pytest.raises(PoolIntegrityError, match="claim pool"):
        read_labels(path, pool, "ann")
