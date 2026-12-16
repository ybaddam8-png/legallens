from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from legallens.adapters.llm_cache import LLMCache, cache_key
from legallens.config.prompts import Prompt
from legallens.domain.errors import BudgetExceededError, CacheMissError, LLMBackendError
from legallens.domain.models import LLMRequest
from legallens.domain.ports import LLMClient
from legallens.stages.claims.parse import build_prompt as claims_prompt
from legallens.stages.claims.parse import parse_claims
from legallens.stages.claims.records import ManifestEntry, PoolRow, claim_id
from legallens.stages.summarize.summary import (
    build_prompt as summary_prompt,
)
from legallens.stages.summarize.summary import check_copy, clean_summary, sentence_count


class Step(NamedTuple):
    """One LLM stage: the client to ask, its prompt file and the model name to request."""

    llm: LLMClient
    prompt: Prompt
    model: str


class Reply(NamedTuple):
    text: str
    model: str
    key: str


class ClauseJob(NamedTuple):
    """Manifest entry plus the canonical clause text and its raw-source offsets."""

    entry: ManifestEntry
    text: str
    span_raw: tuple[int, int]


class Provenance(NamedTuple):
    ollama_seed: int
    ollama_num_ctx: int


class Outcome(NamedTuple):
    rows: list[PoolRow]
    clauses_done: int
    empty_summaries: int
    stopped: str | None


class DryRun(NamedTuple):
    summaries_missing: int
    decompositions_missing: int
    decompositions_unknown: int


def ask(step: Step, prompt_text: str) -> Reply:
    request = LLMRequest(prompt=prompt_text, model=step.model)
    response = step.llm.generate(request)
    return Reply(response.text, response.model, cache_key(request))


def summarize(step: Step, job: ClauseJob) -> Reply:
    return ask(step, summary_prompt(step.prompt.text, job.text))


def make_rows(
    job: ClauseJob, summarizer: Step, decomposer: Step, provenance: Provenance
) -> list[PoolRow]:
    """Summary, then claims, for one clause. Empty summary gives no rows."""
    s = summarize(summarizer, job)
    summary = clean_summary(s.text)
    if not summary:
        return []
    d = ask(decomposer, claims_prompt(decomposer.prompt.text, summary))
    parsed = parse_claims(d.text, summary)
    bad = check_copy(job.text, summary)
    e = job.entry
    return [
        PoolRow(
            claim_id=claim_id(e.contract_id, e.clause_id, i),
            split=e.split,
            rank=e.rank,
            contract_id=e.contract_id,
            clause_id=e.clause_id,
            clause_sha256=e.clause_sha256,
            clause_span_raw=job.span_raw,
            clause_text=job.text,
            summary_text=summary,
            summary_sentences=sentence_count(summary),
            claim_text=claim,
            used_fallback=parsed.used_fallback,
            copy_check="fail" if bad else "pass",
            copy_check_tokens=bad,
            summarizer_model=s.model,
            decomposer_model=d.model,
            summarize_prompt_sha256=summarizer.prompt.sha256,
            decompose_prompt_sha256=decomposer.prompt.sha256,
            summarize_cache_key=s.key,
            decompose_cache_key=d.key,
            ollama_seed=provenance.ollama_seed,
            ollama_num_ctx=provenance.ollama_num_ctx,
        )
        for i, claim in enumerate(parsed.claims)
    ]


def run_summaries(jobs: Sequence[ClauseJob], step: Step) -> tuple[int, str | None]:
    """Phase 1: one summary per clause. (clauses summarized, stop reason or None)."""
    for n, job in enumerate(jobs):
        try:
            summarize(step, job)
        except (BudgetExceededError, LLMBackendError) as exc:
            return n, f"{type(exc).__name__}: {exc}"
    return len(jobs), None


def run_rows(
    jobs: Sequence[ClauseJob], summarizer: Step, decomposer: Step, provenance: Provenance
) -> Outcome:
    """Phase 2. Rows of every finished clause survive a halt. summarizer is cache-only here."""
    rows: list[PoolRow] = []
    done = empty = 0
    for job in jobs:
        try:
            made = make_rows(job, summarizer, decomposer, provenance)
        except CacheMissError:
            return Outcome(rows, done, empty, "a cached summary or claim list is missing")
        except (BudgetExceededError, LLMBackendError) as exc:
            return Outcome(rows, done, empty, f"{type(exc).__name__}: {exc}")
        rows.extend(made)
        done += 1
        empty += not made
    return Outcome(rows, done, empty, None)


def dry_run(
    jobs: Sequence[ClauseJob], cache: LLMCache, summarizer: Step, decomposer: Step
) -> DryRun:
    """Live calls still needed, judged from the cache alone. Makes no model call."""
    s_missing = d_missing = d_unknown = 0
    for job in jobs:
        prompt = summary_prompt(summarizer.prompt.text, job.text)
        cached = cache.get(cache_key(LLMRequest(prompt=prompt, model=summarizer.model)))
        if cached is None:
            s_missing += 1
            d_unknown += 1
            continue
        summary = clean_summary(cached.text)
        request = LLMRequest(
            prompt=claims_prompt(decomposer.prompt.text, summary), model=decomposer.model
        )
        d_missing += cache.get(cache_key(request)) is None
    return DryRun(s_missing, d_missing, d_unknown)


def write_lines(path: Path, lines: Sequence[str]) -> None:
    """Atomic: a crash leaves the previous file whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(f"{line}\n" for line in lines))
    tmp.replace(path)
