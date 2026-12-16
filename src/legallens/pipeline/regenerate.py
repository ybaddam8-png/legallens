"""Wires the F9 loop to the pool's own summarize and decompose steps. Every call goes through
CachedLLM via `ask`; with a replay stack a missing answer raises CacheMissError."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import NamedTuple

from legallens.pipeline.claim_pool import Reply, Step, ask
from legallens.stages.claims.parse import build_prompt as claims_prompt
from legallens.stages.claims.parse import parse_claims
from legallens.stages.claims.records import PoolRow, claim_id
from legallens.stages.regenerate.keys import claim_key
from legallens.stages.regenerate.loop import (
    ClauseResult,
    Fns,
    Round,
    Verify,
    run_clause,
    verified_round,
)
from legallens.stages.regenerate.prompt import build_prompt
from legallens.stages.summarize.summary import check_copy, clean_summary, sentence_count


class RegenSteps(NamedTuple):
    generator: Step  # regenerate prompt, same local model as the pool summaries
    decomposer: Step  # decompose prompt, same decomposer as the pool


class ClauseRegen(NamedTuple):
    result: ClauseResult
    new_rows: list[PoolRow]  # displayed claims of a regenerated round, as pool rows


class Calls:
    """Provenance of each call, by round. Texts stay in the rows, never in logs."""

    def __init__(self) -> None:
        self.generated: list[Reply] = []
        self.decomposed: dict[int, Reply] = {}
        self.fallback: dict[int, bool] = {}


def group_clauses(rows: Iterable[PoolRow], split: str) -> list[list[PoolRow]]:
    """Pool rows of one split grouped by clause, in file order."""
    groups: dict[tuple[str, str], list[PoolRow]] = defaultdict(list)
    for r in rows:
        if r.split == split:
            groups[(r.contract_id, r.clause_id)].append(r)
    return list(groups.values())


def regenerate_clause(
    rows: Sequence[PoolRow], steps: RegenSteps, verify: Verify, max_retries: int
) -> ClauseRegen:
    head = rows[0]
    calls = Calls()

    def generate(clause: str, summary: str, failing: Sequence[str]) -> str:
        reply = ask(steps.generator, build_prompt(steps.generator.prompt.text, clause, summary,
                                                  failing))
        calls.generated.append(reply)
        return clean_summary(reply.text)

    def decompose(summary: str) -> Sequence[str]:
        reply = ask(steps.decomposer, claims_prompt(steps.decomposer.prompt.text, summary))
        parsed = parse_claims(reply.text, summary)
        calls.decomposed[len(calls.generated)] = reply
        calls.fallback[len(calls.generated)] = parsed.used_fallback
        return parsed.claims

    round0 = verified_round(0, head.summary_text, [r.claim_text for r in rows],
                            head.clause_text, verify)
    result = run_clause(head.clause_text, round0, Fns(generate, decompose, verify), max_retries)
    return ClauseRegen(result, new_rows(head, result, steps, calls))


def new_rows(head: PoolRow, result: ClauseResult, steps: RegenSteps, calls: Calls
             ) -> list[PoolRow]:
    k = result.shown_round
    if k == 0:
        return []
    rnd: Round = result.rounds[k]
    gen, dec = calls.generated[k - 1], calls.decomposed[k]
    bad = check_copy(head.clause_text, rnd.summary)
    keep = {s.claim for s in result.shown}
    return [
        head.model_copy(update={
            "claim_id": claim_id(head.contract_id, f"{head.clause_id}#r{k}", i),
            "clause_id": f"{head.clause_id}#r{k}",
            "summary_text": rnd.summary,
            "summary_sentences": sentence_count(rnd.summary),
            "claim_text": claim,
            "used_fallback": calls.fallback[k],
            "copy_check": "fail" if bad else "pass",
            "copy_check_tokens": bad,
            "summarizer_model": gen.model,
            "decomposer_model": dec.model,
            "summarize_prompt_sha256": steps.generator.prompt.sha256,
            "decompose_prompt_sha256": steps.decomposer.prompt.sha256,
            "summarize_cache_key": gen.key,
            "decompose_cache_key": dec.key,
        })
        for i, claim in enumerate(rnd.claims) if claim in keep
    ]


def unlabeled_rows(new: Iterable[PoolRow], round0: Iterable[PoolRow]) -> list[PoolRow]:
    """New claims that need a hand label: drop any whose clause and text repeat a round 0 claim
    or an earlier new claim, because those reuse an existing label."""
    seen = {claim_key(r.clause_sha256, r.claim_text) for r in round0}
    out = []
    for r in new:
        key = claim_key(r.clause_sha256, r.claim_text)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out
