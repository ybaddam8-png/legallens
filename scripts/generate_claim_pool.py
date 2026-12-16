"""Summaries (Ollama) and claims (Gemini) for the ranked clauses of the pool manifest.

Run by hand. Ollama calls are charged to the local guard only, Gemini calls to the daily guard
only. Cached calls cost nothing, so a crashed run resumes where it stopped. Prints counts only,
except --peek, which prints summary and claim text (public CUAD text) to the terminal.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence

import make_cuad_split as cuad
import structlog

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.llm_cache import LLMCache
from legallens.config.prompts import load_prompt
from legallens.config.settings import ROOT, Settings, load_settings
from legallens.domain.errors import PoolIntegrityError
from legallens.domain.models import Span
from legallens.evaluation.gold_pool import freeze_pool
from legallens.obs.logging import configure_logging
from legallens.pipeline import claim_pool as pool
from legallens.pipeline.llm import (
    build_gemini_llm,
    build_local_budget,
    build_local_llm,
    build_replay_llm,
)
from legallens.stages.claims.records import ManifestEntry, PoolRow
from legallens.stages.ingest.normalize import normalize_text

GOLD = ROOT / "data" / "gold"
MANIFEST = GOLD / "claims_pool_manifest.json"
RESULT = ROOT / "results" / "claim_pool.jsonl"
STOP_EXIT = 2
log = structlog.get_logger()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("summarize", "decompose", "all"), default="all")
    p.add_argument("--limit-dev", type=int, default=60)
    p.add_argument("--limit-eval", type=int, default=32)
    p.add_argument("--dry-run", action="store_true", help="count live calls still needed")
    p.add_argument("--peek", type=int, metavar="N", help="print summary and claims of N pool rows")
    p.add_argument("--freeze", action="store_true", help="write data/gold/claim_pool.jsonl")
    return p


def load_jobs(limit_dev: int, limit_eval: int) -> list[pool.ClauseJob]:
    """Ranked manifest entries with canonical clause text rebuilt from the CUAD val contracts."""
    manifest = json.loads(MANIFEST.read_text())
    wanted = [ManifestEntry(split="dev", **e) for e in manifest["dev"][:limit_dev]]
    wanted += [ManifestEntry(split="eval", **e) for e in manifest["eval"][:limit_eval]]
    contracts = cuad.read_contracts({e.contract_id for e in wanted})
    norms = {t: normalize_text(ctx) for t, (ctx, _) in contracts.items()}
    jobs = []
    for e in wanted:
        norm = norms[e.contract_id]
        text = norm.text[e.span[0] : e.span[1]]
        if hashlib.sha256(text.encode()).hexdigest() != e.clause_sha256:
            raise SystemExit(f"STOP: clause hash differs from the manifest (rank {e.rank})")
        raw = norm.to_raw(Span(start=e.span[0], end=e.span[1]))
        jobs.append(pool.ClauseJob(e, text, (raw.start, raw.end)))
    return jobs


def peek(n: int) -> int:
    """Summary and claim text of the first n pool rows. Never clause text, never written."""
    rows = [PoolRow.model_validate_json(x) for x in RESULT.read_text().splitlines()[:n]]
    last = ""
    for r in rows:
        if r.clause_sha256 != last:
            print(f"\nSUMMARY [{r.split} rank {r.rank}]: {r.summary_text}")
            last = r.clause_sha256
        tags = (" [fallback]" if r.used_fallback else "") + (
            f" [copy-check: {', '.join(r.copy_check_tokens)}]" if r.copy_check == "fail" else ""
        )
        print(f"  - {r.claim_text}{tags}")
    return 0


def steps(
    settings: Settings, local: BudgetGuard, remote: BudgetGuard, live: str
) -> tuple[pool.Step, pool.Step]:
    """(summarizer, decomposer). A live phase gets a real client; the other reads the cache."""
    replay = build_replay_llm(settings, local)
    summ_llm = build_local_llm(settings, local) if live == "summarize" else replay
    dec_llm = build_gemini_llm(settings, remote) if live == "decompose" else replay
    s = pool.Step(summ_llm, load_prompt("summarize_v1"), settings.ollama_model)
    d = pool.Step(dec_llm, load_prompt("decompose_v1"), settings.llm_model)
    return s, d


def report(rows: Sequence[PoolRow], outcome: pool.Outcome) -> None:
    n = len(rows)
    tokens = sum(len(r.claim_text.split()) for r in rows)
    print(f"clauses done={outcome.clauses_done} empty summaries={outcome.empty_summaries}")
    print(f"claims={n} avg tokens={tokens / n if n else 0:.1f} "
          f"fallback={sum(r.used_fallback for r in rows)} "
          f"copy-check fail={sum(r.copy_check == 'fail' for r in rows)} "
          f"summary sentences outside 1-3={sum(not 1 <= r.summary_sentences <= 3 for r in rows)}")


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.peek is not None:
        return peek(args.peek)
    configure_logging()
    settings = load_settings()
    jobs = load_jobs(args.limit_dev, args.limit_eval)
    prov = pool.Provenance(settings.random_seed, settings.ollama_num_ctx)
    gemini = BudgetGuard(
        settings.max_calls_per_job, settings.daily_call_budget,
        ROOT / settings.cache_dir / "budget.sqlite",
    )
    local = build_local_budget(settings)
    if args.dry_run:
        s, d = steps(settings, local, gemini, "none")
        print(pool.dry_run(jobs, LLMCache(ROOT / settings.cache_dir / "llm"), s, d))
        return 0
    if args.freeze:
        return freeze(jobs, settings, local, prov)
    if args.phase in ("summarize", "all"):
        s, d = steps(settings, local, gemini, "summarize")
        done, stop = pool.run_summaries(jobs, s)
        print(f"summaries ready={done}/{len(jobs)} local calls={local.job_calls}")
        if stop:
            print(f"STOPPED: {stop}")
            return STOP_EXIT
    if args.phase in ("decompose", "all"):
        s, d = steps(settings, local, gemini, "decompose")
        outcome = pool.run_rows(jobs, s, d, prov)
        pool.write_lines(RESULT, [r.model_dump_json() for r in outcome.rows])
        report(outcome.rows, outcome)
        print(f"gemini calls={gemini.job_calls} -> {RESULT.relative_to(ROOT)}")
        if outcome.stopped:
            print(f"STOPPED: {outcome.stopped}")
            return STOP_EXIT
    return 0


def freeze(
    jobs: list[pool.ClauseJob], settings: Settings, local: BudgetGuard, prov: pool.Provenance
) -> int:
    """Rebuild every row from the cache alone (no call, no charge) and append what is new."""
    s, d = steps(settings, local, local, "none")
    outcome = pool.run_rows(jobs, s, d, prov)
    if outcome.stopped:
        print(f"INCOMPLETE: {outcome.stopped}; run both phases first")
        return 1
    try:
        frozen = freeze_pool(GOLD / "claim_pool.jsonl", GOLD / "claim_pool.sha256", outcome.rows)
    except PoolIntegrityError as exc:
        print(f"STOP: {exc}")
        return 1
    print(f"frozen rows added={frozen.added} total={frozen.total}")
    print((GOLD / "claim_pool.sha256").read_text().splitlines()[-1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
