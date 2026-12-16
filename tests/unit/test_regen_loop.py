from collections.abc import Sequence
from pathlib import Path

import pytest

from legallens.config.prompts import load_prompt
from legallens.domain.models import Label
from legallens.stages.regenerate.loop import Fns, Round, run_clause, verified_round
from legallens.stages.regenerate.prompt import build_prompt

CLAUSE = "The Licensee pays within 30 days."


def verdict(clause: str, claim: str) -> Label:
    if "bad" in claim:
        return Label.UNSUPPORTED
    return Label.ABSTAIN if "unsure" in claim else Label.SUPPORTED


class Fake:
    """Scripted generator and decomposer that record what they were given."""

    def __init__(self, summaries: list[str], claims: list[list[str]]) -> None:
        self.summaries, self.claims = list(summaries), list(claims)
        self.gen_args: list[tuple[str, str, tuple[str, ...]]] = []
        self.dec_args: list[str] = []

    def generate(self, clause: str, summary: str, failing: Sequence[str]) -> str:
        self.gen_args.append((clause, summary, tuple(failing)))
        return self.summaries.pop(0)

    def decompose(self, summary: str) -> list[str]:
        self.dec_args.append(summary)
        return self.claims.pop(0)

    def fns(self) -> Fns:
        return Fns(self.generate, self.decompose, verdict)


def start(*claims: str) -> Round:
    return verified_round(0, "round zero summary", claims, CLAUSE, verdict)


def test_no_unsupported_means_no_call_and_abstain_is_kept_and_flagged() -> None:
    fake = Fake([], [])
    r = run_clause(CLAUSE, start("good one", "unsure one"), fake.fns(), 2)
    assert fake.gen_args == [] and r.retries_used == 0 and not r.partially_verified
    assert [s.verdict for s in r.shown] == [Label.SUPPORTED, Label.ABSTAIN]
    assert r.shown_round == 0


def test_retry_gets_clause_previous_summary_and_failing_claims_only() -> None:
    fake = Fake(["fixed summary"], [["good new"]])
    r = run_clause(CLAUSE, start("good one", "bad one", "bad two"), fake.fns(), 2)
    assert fake.gen_args == [(CLAUSE, "round zero summary", ("bad one", "bad two"))]
    assert fake.dec_args == ["fixed summary"]  # the decomposer sees the summary only
    assert r.retries_used == 1 and r.shown_round == 1 and not r.partially_verified
    assert [s.claim for s in r.shown] == ["good new"]


def test_after_the_last_retry_unsupported_claims_are_removed_and_clause_is_marked() -> None:
    fake = Fake(["s1", "s2"], [["good a", "bad b"], ["good c", "bad d"]])
    r = run_clause(CLAUSE, start("bad z"), fake.fns(), 2)
    assert r.retries_used == 2 and r.shown_round == 2 and r.partially_verified
    assert [s.claim for s in r.shown] == ["good c"]
    assert fake.gen_args[1][1:] == ("s1", ("bad b",))  # round 2 fixes round 1, not round 0


def test_empty_retry_is_spent_then_a_later_valid_round_is_shown() -> None:
    fake = Fake(["  ", "s2"], [["good c"]])
    r = run_clause(CLAUSE, start("bad z"), fake.fns(), 2)
    assert [x.valid for x in r.rounds] == [True, False, True]
    assert r.shown_round == 2 and not r.partially_verified
    assert fake.gen_args[1] == (CLAUSE, "round zero summary", ("bad z",))


def test_no_valid_regenerated_round_shows_round_zero_minus_unsupported() -> None:
    fake = Fake(["", ""], [])
    r = run_clause(CLAUSE, start("good a", "bad b"), fake.fns(), 2)
    assert r.retries_used == 2 and r.shown_round == 0 and r.partially_verified
    assert [s.claim for s in r.shown] == ["good a"]


def test_decomposer_returning_nothing_is_an_invalid_round() -> None:
    fake = Fake(["s1", "s2"], [[], ["good c"]])
    r = run_clause(CLAUSE, start("bad z"), fake.fns(), 2)
    assert [x.valid for x in r.rounds] == [True, False, True] and r.shown_round == 2


def test_zero_retries_never_calls_and_still_drops_unsupported() -> None:
    fake = Fake([], [])
    r = run_clause(CLAUSE, start("good a", "bad b"), fake.fns(), 0)
    assert fake.gen_args == [] and r.partially_verified and len(r.shown) == 1


def test_prompt_fills_each_slot_once_and_never_reexpands_contract_braces() -> None:
    tpl = "C:{clause}\nS:{summary}\nU:{claims}"
    out = build_prompt(tpl, "text {claims} {summary}", "old", ["a", "b"])
    assert out == "C:text {claims} {summary}\nS:old\nU:- a\n- b"
    with pytest.raises(ValueError, match="clause"):
        build_prompt("{summary}{claims}", "c", "s", [])
    with pytest.raises(ValueError, match="claims"):
        build_prompt("{clause}{summary}{claims}{claims}", "c", "s", [])


def test_shipped_prompt_has_the_three_slots_and_a_recorded_hash() -> None:
    p = load_prompt("regenerate_v1", Path(__file__).parents[2] / "configs" / "prompts")
    assert build_prompt(p.text, "C", "S", ["x"]).count("- x") == 1
    assert len(p.sha256) == 64
