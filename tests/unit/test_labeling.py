import json
from collections.abc import Callable, Iterator
from pathlib import Path

import jsonschema

from legallens.evaluation.gold_pool import LoadedPool, load_pool, read_labels, write_labels
from legallens.stages.claims import labeling as lab
from legallens.stages.claims.records import PoolRow
from legallens.stages.claims.status import (
    Counts,
    make_subset,
    merge_labels,
    skip_rate,
    split_counts,
    unsupported_still_needed,
)
from tests.fixtures.claim_pool import pool_row

SCHEMA = Path(__file__).resolve().parents[2] / "data" / "gold" / "schema" / "claims.schema.json"
IDS = [f"cl-{i}" for i in range(5)]


def _rows() -> dict[str, PoolRow]:
    return {i: pool_row(i, "dev" if n < 3 else "eval") for n, i in enumerate(IDS)}


class Script:
    """Scripted terminal: keys come from a list, output is collected."""

    def __init__(self, keys: list[str]) -> None:
        self.keys: Iterator[str] = iter(keys)
        self.out: list[str] = []
        self.saved: list[dict[str, lab.Answer]] = []

    def io(self) -> lab.Io:
        return lab.Io(lambda _prompt: next(self.keys, "q"), self.out.append)

    def save(self, answers: object) -> None:
        self.saved.append(dict(answers))  # type: ignore[call-overload]


def _run(order: list[str], keys: list[str], answers: dict[str, lab.Answer] | None = None) -> tuple[
    lab.LabelSession, Script
]:
    session = lab.LabelSession(order, answers or {})
    term = Script(keys)
    clock: Callable[[], str] = lambda: "2026-12-16T10:00:00+00:00"  # noqa: E731
    lab.run_labeling(session, _rows(), term.io(), term.save, clock)
    return session, term


def test_answers_advance_and_autosave_after_each_one() -> None:
    session, term = _run(IDS, ["s", "u", "x", "q"])
    assert [a.label for a in session.answers.values()] == ["supported", "unsupported", "skip"]
    assert [len(s) for s in term.saved] == [1, 2, 3]
    assert session.current() == IDS[3]


def test_back_revises_the_previous_answer_and_shows_it() -> None:
    session, term = _run(IDS, ["s", "b", "u", "q"])
    assert session.answers[IDS[0]].label == "unsupported"
    assert any("earlier answer: supported" in line for line in term.out)
    session, _ = _run(IDS, ["b", "b", "q"])
    assert session.pos == 0


def test_bad_keys_are_ignored_and_case_does_not_matter() -> None:
    session, term = _run(IDS, ["zz", "", "S", "q"])
    assert len(session.answers) == 1
    assert sum("Answer s, u, x, b or q." in line for line in term.out) == 2


def test_resume_starts_at_the_first_unanswered_claim() -> None:
    first, _ = _run(IDS, ["s", "s", "q"])
    resumed, term = _run(IDS, ["u", "q"], first.answers)
    assert resumed.answers[IDS[2]].label == "unsupported"
    assert any("3/5" in line for line in term.out)


def test_finishing_offers_revision_and_quits_on_anything_else() -> None:
    session, term = _run(IDS[:2], ["s", "s", "b", "x", "q"])
    assert session.answers[IDS[1]].label == "skip"
    assert any("All claims" in line for line in term.out)


def test_the_screen_shows_clause_and_one_claim_and_nothing_else() -> None:
    _, term = _run(IDS, ["s", "q"])
    shown = "\n".join(term.out)
    assert "CLAUSE-TEXT-cl-0" in shown
    assert "CLAIM-TEXT-cl-0" in shown
    for secret in ("SECRET-SUMMARY", "SECRET-GENERATOR", "SECRET-DECOMPOSER", "fallback", "copy"):
        assert secret not in shown
    assert "CLAIM-TEXT-cl-1" not in shown.split("CLAIM-TEXT-cl-0")[0]


def test_order_is_a_seeded_shuffle_of_sorted_ids() -> None:
    assert lab.shuffled_order(reversed(IDS), 42) == lab.shuffled_order(IDS, 42)  # type: ignore[arg-type]
    assert sorted(lab.shuffled_order(IDS, 42)) == IDS
    assert lab.shuffled_order(IDS, 42) != lab.shuffled_order(IDS, 43)


def test_label_records_validate_against_the_schema_and_carry_the_pool_hash(
    tmp_path: Path,
) -> None:
    rows = _rows()
    answers = {
        IDS[0]: lab.Answer("supported", "2026-12-16T10:00:00+00:00"),
        IDS[1]: lab.Answer("unsupported", "2026-12-16T10:00:01+00:00"),
        IDS[2]: lab.Answer("skip", "2026-12-16T10:00:02+00:00"),
    }
    records = lab.label_rows(answers, rows, "ann", ("a" * 64, 42))
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()))
    for rec in records:
        assert list(validator.iter_errors(json.loads(rec.model_dump_json()))) == []
        assert (rec.pool_sha256, rec.source, rec.mutation) == ("a" * 64, "generated", None)
    assert [r.order_index for r in records] == sorted(r.order_index for r in records)
    assert "SECRET" not in "".join(r.model_dump_json() for r in records)


def test_status_counts_merge_and_needs() -> None:
    pool = list(_rows().values())
    ann1 = {IDS[0]: "supported", IDS[1]: "unsupported", IDS[3]: "skip"}
    ann2 = {IDS[1]: "supported", IDS[2]: "unsupported"}
    merged, disputed = merge_labels({"b": ann2, "a": ann1})
    assert disputed == 1
    assert merged[IDS[1]] == "unsupported"
    counts = split_counts(pool, merged)
    assert counts["dev"] == Counts(1, 1 + 1, 0, 0)
    assert counts["eval"] == Counts(0, 0, 1, 1)
    assert unsupported_still_needed(counts["dev"]) == 38
    assert unsupported_still_needed(Counts(0, 99, 0, 0)) == 0
    assert skip_rate(counts["eval"]) == 1.0
    assert skip_rate(Counts(0, 0, 0, 3)) == 0.0


def test_subset_is_seeded_proportional_and_ignores_labels() -> None:
    pool = [pool_row(f"d{i}", "dev") for i in range(30)] + [
        pool_row(f"e{i}", "eval") for i in range(10)
    ]
    picked = make_subset(pool, 20, 42)
    assert (len(picked["dev"]), len(picked["eval"])) == (15, 5)
    assert picked == make_subset(list(reversed(pool)), 20, 42)
    assert picked != make_subset(pool, 20, 7)
    assert all(i.startswith("d") for i in picked["dev"])


def test_read_back_what_was_written(tmp_path: Path) -> None:
    from legallens.evaluation.gold_pool import freeze_pool

    pool_path, sha_path = tmp_path / "p.jsonl", tmp_path / "p.sha256"
    freeze_pool(pool_path, sha_path, list(_rows().values()))
    pool: LoadedPool = load_pool(pool_path, sha_path)
    by_id = {r.claim_id: r for r in pool.rows}
    answers = {IDS[2]: lab.Answer("unsupported", "2026-12-16T10:00:00+00:00")}
    path = tmp_path / "claims_labels_x.jsonl"
    write_labels(path, lab.label_rows(answers, by_id, "x", (pool.sha256, 42)))
    assert read_labels(path, pool, "x") == answers
