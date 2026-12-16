from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from legallens.domain.errors import PoolIntegrityError
from legallens.pipeline.claim_pool import write_lines
from legallens.stages.claims.labeling import Answer
from legallens.stages.claims.pool import (
    freeze_lines,
    history_line,
    parse_pool,
    verify_pool,
)
from legallens.stages.claims.records import LabelRow, PoolRow


class LoadedPool(NamedTuple):
    rows: list[PoolRow]
    sha256: str
    known: frozenset[str]


class Frozen(NamedTuple):
    added: int
    total: int


def load_pool(pool_path: Path, sha_path: Path) -> LoadedPool:
    """The frozen pool, or PoolIntegrityError if it does not match its recorded sha256."""
    if not pool_path.exists() or not sha_path.exists():
        raise PoolIntegrityError("claim pool or its sha256 file is missing; run --freeze first")
    data = pool_path.read_bytes()
    sha, known = verify_pool(data, sha_path.read_text())
    return LoadedPool(parse_pool(data), sha, known)


def read_labels(path: Path, pool: LoadedPool, annotator: str) -> dict[str, Answer]:
    """Answers of one label file; every record must belong to this pool's hash history."""
    if not path.exists():
        return {}
    ids = {r.claim_id for r in pool.rows}
    answers: dict[str, Answer] = {}
    for line in path.read_text().splitlines():
        row = LabelRow.model_validate_json(line)
        if row.pool_claim_id not in ids or row.pool_sha256 not in pool.known:
            raise PoolIntegrityError(f"{path.name}: a label does not belong to this claim pool")
        if row.annotator != annotator:
            raise PoolIntegrityError(f"{path.name}: a label names a different annotator")
        answers[row.pool_claim_id] = Answer(row.label, row.labeled_at)
    return answers


def write_labels(path: Path, rows: Sequence[LabelRow]) -> None:
    write_lines(path, [r.model_dump_json() for r in rows])


def freeze_pool(pool_path: Path, sha_path: Path, fresh: Sequence[PoolRow]) -> Frozen:
    """First freeze writes the pool; later ones only append rows that are not frozen yet."""
    existing = pool_path.read_text().splitlines() if pool_path.exists() else []
    if existing:
        load_pool(pool_path, sha_path)
    lines = freeze_lines(existing, [r.model_dump_json() for r in fresh])
    if lines == existing:
        return Frozen(0, len(lines))
    write_lines(pool_path, lines)
    previous = sha_path.read_text() if existing else ""
    sha_path.write_text(previous + history_line(pool_path.read_bytes(), len(lines)) + "\n")
    return Frozen(len(lines) - len(existing), len(lines))
