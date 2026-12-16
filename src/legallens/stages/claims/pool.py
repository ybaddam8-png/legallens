import hashlib

from legallens.domain.errors import PoolIntegrityError
from legallens.stages.claims.records import PoolRow


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def history_line(data: bytes, rows: int) -> str:
    """`<sha256> <bytes> <rows>`: the pool file is append-only, so every older line stays valid."""
    return f"{sha256_hex(data)} {len(data)} {rows}"


def parse_history(text: str) -> list[tuple[str, int, int]]:
    try:
        return [
            (sha, int(size), int(rows))
            for sha, size, rows in (ln.split() for ln in text.splitlines() if ln.strip())
        ]
    except ValueError:
        raise PoolIntegrityError("claim_pool.sha256 is malformed") from None


def verify_pool(data: bytes, history_text: str) -> tuple[str, frozenset[str]]:
    """(current sha256, every recorded sha256) or PoolIntegrityError.

    The last line must hash the whole file; each earlier line must hash the prefix it recorded.
    """
    history = parse_history(history_text)
    if not history:
        raise PoolIntegrityError("claim_pool.sha256 has no entries")
    for sha, size, _ in history:
        if size > len(data) or sha256_hex(data[:size]) != sha:
            raise PoolIntegrityError(f"claim pool does not match recorded sha256 {sha[:12]}")
    if history[-1][1] != len(data):
        raise PoolIntegrityError("claim pool has bytes after the last recorded sha256")
    return history[-1][0], frozenset(sha for sha, _, _ in history)


def parse_pool(data: bytes) -> list[PoolRow]:
    return [PoolRow.model_validate_json(line) for line in data.decode().splitlines() if line]


def freeze_lines(existing: list[str], fresh: list[str]) -> list[str]:
    """Frozen lines stay byte for byte; only lines not yet frozen are appended, in order."""
    known = set(existing)
    missing = known - set(fresh)
    if missing:
        raise PoolIntegrityError(f"{len(missing)} frozen row(s) differ from the regenerated pool")
    return existing + [line for line in fresh if line not in known]
