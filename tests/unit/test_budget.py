from datetime import date
from pathlib import Path

import pytest

from legallens.adapters.budget import BudgetGuard
from legallens.domain.errors import BudgetExceededError


def test_per_job_cap(tmp_path: Path) -> None:
    guard = BudgetGuard(2, 100, tmp_path / "b.sqlite")
    guard.charge()
    guard.charge()
    with pytest.raises(BudgetExceededError, match="per_job"):
        guard.charge()
    assert guard.job_calls == 2


def test_daily_cap_spans_jobs_and_resets_next_day(tmp_path: Path) -> None:
    db = tmp_path / "b.sqlite"
    day = [date(2026, 10, 5)]
    first = BudgetGuard(10, 2, db, today=lambda: day[0])
    first.charge()
    first.charge()
    second = BudgetGuard(10, 2, db, today=lambda: day[0])
    with pytest.raises(BudgetExceededError, match="daily"):
        second.charge()
    assert second.job_calls == 0
    day[0] = date(2026, 10, 6)
    second.charge()
    assert second.job_calls == 1
