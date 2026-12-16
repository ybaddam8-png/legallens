"""F9 regeneration loop for one clause. Generator, decomposer and verifier are callables.

Round 0 is given and never regenerated. A retry runs only while the last valid round still has
an unsupported claim. Abstain claims never trigger a retry: they are kept and flagged.
"""

from collections.abc import Callable, Sequence
from typing import NamedTuple

from legallens.domain.models import Label

Generate = Callable[[str, str, Sequence[str]], str]  # clause, previous summary, failing claims
Decompose = Callable[[str], Sequence[str]]  # summary only, never the clause
Verify = Callable[[str, str], Label]  # clause, claim


class Fns(NamedTuple):
    generate: Generate
    decompose: Decompose
    verify: Verify


class Round(NamedTuple):
    number: int
    summary: str
    claims: tuple[str, ...]
    verdicts: tuple[Label, ...]

    @property
    def valid(self) -> bool:
        return bool(self.claims)

    def failing(self) -> tuple[str, ...]:
        return tuple(c for c, v in zip(self.claims, self.verdicts, strict=True)
                     if v is Label.UNSUPPORTED)


class Shown(NamedTuple):
    claim: str
    verdict: Label  # supported, or abstain (kept and flagged)


class ClauseResult(NamedTuple):
    rounds: tuple[Round, ...]
    shown_round: int  # index of the round the displayed claims come from
    shown: tuple[Shown, ...]
    partially_verified: bool  # claims were removed because they stayed unsupported

    @property
    def retries_used(self) -> int:
        return len(self.rounds) - 1


def verified_round(number: int, summary: str, claims: Sequence[str], clause: str, verify: Verify
                   ) -> Round:
    return Round(number, summary, tuple(claims), tuple(verify(clause, c) for c in claims))


def run_clause(clause: str, round0: Round, fns: Fns, max_retries: int) -> ClauseResult:
    """Retries are spent even when the generator returns an empty summary."""
    rounds = [round0]
    last = round0
    for k in range(1, max_retries + 1):
        failing = last.failing()
        if not failing:
            break
        summary = " ".join(fns.generate(clause, last.summary, failing).split())
        if not summary:
            rounds.append(Round(k, "", (), ()))
            continue
        new = verified_round(k, summary, fns.decompose(summary), clause, fns.verify)
        rounds.append(new if new.valid else Round(k, "", (), ()))
        if new.valid:
            last = new
    shown = tuple(Shown(c, v) for c, v in zip(last.claims, last.verdicts, strict=True)
                  if v is not Label.UNSUPPORTED)
    return ClauseResult(tuple(rounds), last.number, shown, bool(last.failing()))
