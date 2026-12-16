import csv
import io

import pytest

from legallens.domain.errors import RegenLabelError, VerifierConfigError
from legallens.evaluation import regen_report
from legallens.evaluation.regen_eval import (
    ArmRow,
    build_outcomes,
    evaluate,
    refuse_dev_claims,
    summarize,
)
from legallens.evaluation.regen_labels import label_index
from legallens.pipeline.regenerate import unlabeled_rows
from legallens.stages.claims.labeling import Answer
from legallens.stages.claims.records import PoolRow
from tests.fixtures.regen import ScriptLLM, clause_rows, regen_steps, verdict

HUMAN = {"good a1": "supported", "bad a2": "unsupported", "good a3": "supported",
         "good b1": "supported", "unsure b2": "unsupported", "good a4": "unsupported"}


def scenario(human: dict[str, str] | None = None):  # type: ignore[no-untyped-def]
    rows = (clause_rows("A", ["good a1", "bad a2", "good a3"])
            + clause_rows("B", ["good b1", "unsure b2"]) + clause_rows("A", ["dev x"], "dev"))
    llm = ScriptLLM(["new A"], [["good a1", "good a4"]])
    outcomes = build_outcomes(rows, regen_steps(llm), verdict, 2)
    new = unlabeled_rows((r for o in outcomes for r in o.regen.new_rows), rows)
    labels = human or HUMAN
    answers = {r.claim_id: Answer(labels[r.claim_text], "t")  # type: ignore[arg-type]
               for r in [*rows, *new] if r.claim_text in labels}
    index = label_index([(rows, answers), (new, answers)])
    return outcomes, index


def by(rows: list[ArmRow], view: str, arm: str) -> ArmRow:
    return next(r for r in rows if r.view == view and r.arm == arm)


def test_rates_use_human_labels_and_flag_only_is_scored_three_ways() -> None:
    outcomes, index = scenario()
    rows = evaluate(outcomes, index, 42)
    no = by(rows, "all_clauses", "no_verifier")
    assert (no.totals["displayed"], no.totals["scored"], no.totals["unsupported"]) == (5, 5, 2)
    assert no.rate.rate == pytest.approx(0.4)
    assert by(rows, "all_clauses", "flag_only_all").rate.rate == pytest.approx(0.4)
    assert by(rows, "all_clauses", "flag_only_supported_shown").rate.rate == 0.0
    assert by(rows, "all_clauses", "flag_only_flagged").rate.rate == 1.0
    assert by(rows, "all_clauses", "flag_only_all").diff_vs_no_verifier.low == 0.0


def test_regenerate_arm_reports_removals_loss_and_retention_beside_the_rate() -> None:
    outcomes, index = scenario()
    r = by(evaluate(outcomes, index, 42), "all_clauses", "regenerate")
    assert r.rate.rate == pytest.approx(0.5) and r.totals["displayed"] == 4
    assert r.totals["removed"] == 0 and r.totals["empty"] == 0
    assert r.totals["round0_supported"] - r.totals["supported"] == 1  # a3 lost, a4 not supported
    assert r.totals["round0_n"] == 5


def test_regenerated_clauses_only_view_and_summary_counts() -> None:
    outcomes, index = scenario()
    rows = evaluate(outcomes, index, 42)
    assert by(rows, "regenerated_clauses_only", "no_verifier").n_clauses == 1
    assert by(rows, "regenerated_clauses_only", "no_verifier").rate.rate == pytest.approx(1 / 3)
    s = summarize(outcomes)
    assert (s.clauses, s.regenerated, s.retries_used, s.partially_verified) == (2, 1, 1, 0)


def test_dev_clauses_are_never_part_of_the_ablation() -> None:
    outcomes, _ = scenario()
    assert len(outcomes) == 2


def test_identical_claim_reuses_its_round_zero_label() -> None:
    outcomes, index = scenario()  # "good a1" is regenerated but has no row in the new-claims file
    evaluate(outcomes, index, 42)


def test_displayed_claim_without_a_label_fails_loudly_naming_clauses_only() -> None:
    human = {k: v for k, v in HUMAN.items() if k != "good a4"}
    outcomes, index = scenario(human)
    with pytest.raises(RegenLabelError, match="1 clause") as err:
        evaluate(outcomes, index, 42)
    assert "cA" in str(err.value) and "good a4" not in str(err.value)


def test_conflicting_labels_for_the_same_claim_stop_the_run() -> None:
    rows = clause_rows("A", ["good a1"])
    other = [rows[0].model_copy(update={"claim_id": "cl-other"})]
    sources = [(rows, {rows[0].claim_id: Answer("supported", "t")}),
               (other, {"cl-other": Answer("unsupported", "t")})]
    with pytest.raises(RegenLabelError, match="conflicting"):
        label_index(sources)


def test_skips_are_displayed_but_not_scored() -> None:
    outcomes, index = scenario({**HUMAN, "good a3": "skip"})
    no = by(evaluate(outcomes, index, 42), "all_clauses", "no_verifier")
    assert (no.totals["displayed"], no.totals["scored"]) == (5, 4)
    assert no.rate.rate == pytest.approx(2 / 4)


def test_bootstrap_is_reproducible_with_seed_42() -> None:
    outcomes, index = scenario()
    assert evaluate(outcomes, index, 42) == evaluate(outcomes, index, 42)


def test_report_has_counts_and_never_claim_or_clause_text() -> None:
    outcomes, index = scenario()
    rows = evaluate(outcomes, index, 42)
    md = regen_report.to_markdown(rows, summarize(outcomes))
    parsed = list(csv.reader(io.StringIO(regen_report.to_csv(rows))))
    assert tuple(parsed[0]) == regen_report.HEAD and len(parsed) == 1 + len(rows)
    assert "removed" in md and "supported_lost" in md and "empty_clauses" in md
    for secret in ("good a1", "Clause A text", "new A", "bad a2"):
        assert secret not in md and secret not in regen_report.to_csv(rows)


def test_eval_claims_used_for_tuning_are_refused() -> None:
    rows: list[PoolRow] = clause_rows("A", ["x"])
    with pytest.raises(VerifierConfigError, match="1 eval claim"):
        refuse_dev_claims(rows, [rows[0].claim_id])
    refuse_dev_claims(rows, ["cl-elsewhere"])
