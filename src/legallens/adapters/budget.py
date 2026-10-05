import sqlite3
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path

from legallens.domain.errors import BudgetExceededError


def utc_today() -> date:
    return datetime.now(UTC).date()


class BudgetGuard:
    """Call ceilings. One instance per job; the daily count persists in SQLite per UTC day.

    Only live calls are charged. Cache hits and replay never reach `charge`.
    """

    def __init__(
        self,
        max_calls_per_job: int,
        daily_call_budget: int,
        db_path: Path,
        today: Callable[[], date] = utc_today,
    ) -> None:
        self._max_job = max_calls_per_job
        self._max_day = daily_call_budget
        self._db_path = db_path
        self._today = today
        self.job_calls = 0
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls (day TEXT PRIMARY KEY, n INTEGER NOT NULL)"
            )

    def charge(self) -> None:
        """Record one live call, or raise BudgetExceededError before it is made."""
        if self.job_calls >= self._max_job:
            raise BudgetExceededError("max_calls_per_job reached")
        with closing(sqlite3.connect(self._db_path, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT n FROM calls WHERE day = ?", (self._today().isoformat(),)
                ).fetchone()
                if row and row[0] >= self._max_day:
                    raise BudgetExceededError("daily_call_budget reached")
                db.execute(
                    "INSERT INTO calls (day, n) VALUES (?, 1) "
                    "ON CONFLICT(day) DO UPDATE SET n = n + 1",
                    (self._today().isoformat(),),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        self.job_calls += 1
