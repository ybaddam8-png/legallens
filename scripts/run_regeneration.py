"""F9 regeneration loop over the frozen pool's eval clauses. Run by hand; tests never call it.

--dry-run   count eval clauses whose loop is not fully cached (no call, no charge)
--live      run the loop: regenerate summaries (Ollama, local guard) and decompose them
            (Gemini, daily guard). Cached calls cost nothing, so a crashed run resumes.
--freeze    from the cache alone, append the new claims that need a hand label to
            data/gold/regen_pool.jsonl (label them with label_claims.py --pool regen_pool)
Round 0 is read from the pool and never regenerated. Prints counts only, never text.
"""

import argparse
import sys

import structlog

from legallens.adapters.budget import BudgetGuard
from legallens.config.prompts import load_prompt
from legallens.config.settings import ROOT, Settings, load_settings
from legallens.domain.errors import (
    BudgetExceededError,
    CacheMissError,
    LLMBackendError,
    PoolIntegrityError,
    VerifierConfigError,
)
from legallens.evaluation.gold_pool import freeze_pool, load_pool
from legallens.evaluation.regen_eval import ClauseOutcome, build_outcomes, summarize
from legallens.evaluation.regen_run import GOLD, REGEN_POOL
from legallens.evaluation.regen_stack import load_verifier, replay_steps
from legallens.obs.logging import configure_logging
from legallens.pipeline.claim_pool import Step
from legallens.pipeline.llm import build_gemini_llm, build_local_budget, build_local_llm
from legallens.pipeline.regenerate import RegenSteps, group_clauses, unlabeled_rows
from legallens.stages.claims.records import PoolRow
from legallens.stages.regenerate.loop import Verify

STOP_EXIT = 2
log = structlog.get_logger()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--freeze", action="store_true")
    return p


def live_steps(settings: Settings, local: BudgetGuard, remote: BudgetGuard) -> RegenSteps:
    return RegenSteps(
        Step(build_local_llm(settings, local), load_prompt("regenerate_v1"), settings.ollama_model),
        Step(build_gemini_llm(settings, remote), load_prompt("decompose_v1"), settings.llm_model),
    )


def dry_run(rows: list[PoolRow], settings: Settings, verify: Verify) -> int:
    steps, stuck, done = replay_steps(settings), 0, 0
    for group in group_clauses(rows, "eval"):
        try:
            build_outcomes(group, steps, verify, settings.max_regenerations)
            done += 1
        except CacheMissError:
            stuck += 1
    print(f"eval clauses cached={done} needing live calls={stuck} "
          f"(at most {stuck * settings.max_regenerations * 2} calls)")
    return 0


def live(rows: list[PoolRow], settings: Settings, verify: Verify) -> int:
    local = build_local_budget(settings)
    remote = BudgetGuard(settings.max_calls_per_job, settings.daily_call_budget,
                         ROOT / settings.cache_dir / "budget.sqlite")
    steps = live_steps(settings, local, remote)
    try:
        outcomes = build_outcomes(rows, steps, verify, settings.max_regenerations)
    except (BudgetExceededError, LLMBackendError) as exc:
        print(f"STOPPED: {type(exc).__name__}: {exc}; local calls={local.job_calls} "
              f"gemini calls={remote.job_calls}; rerun to resume from the cache")
        return STOP_EXIT
    print(f"{summarize(outcomes)} local calls={local.job_calls} gemini calls={remote.job_calls}")
    return 0


def freeze(rows: list[PoolRow], settings: Settings, verify: Verify) -> int:
    outcomes: list[ClauseOutcome] = build_outcomes(
        rows, replay_steps(settings), verify, settings.max_regenerations)
    new = unlabeled_rows((r for o in outcomes for r in o.regen.new_rows), rows)
    frozen = freeze_pool(GOLD / f"{REGEN_POOL}.jsonl", GOLD / f"{REGEN_POOL}.sha256", new)
    print(f"{summarize(outcomes)} new claims needing labels={len(new)} "
          f"frozen rows added={frozen.added} total={frozen.total}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    configure_logging()
    settings = load_settings()
    try:
        rows = load_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256").rows
        _, verify = load_verifier()
        if args.dry_run:
            return dry_run(rows, settings, verify)
        if args.live:
            return live(rows, settings, verify)
        return freeze(rows, settings, verify)
    except (PoolIntegrityError, VerifierConfigError, CacheMissError) as exc:
        print(f"STOP: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
