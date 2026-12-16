import hashlib
import json
from typing import Any

from legallens.config.prompts import Prompt
from legallens.domain.errors import BudgetExceededError
from legallens.domain.models import LLMRequest, LLMResponse
from legallens.pipeline.claim_pool import ClauseJob, Step
from legallens.stages.claims.records import ManifestEntry, PoolRow

CLAUSE = "The Licensee shall pay the Licensor 30 days after each invoice. Fees are fixed."
SUMMARY_TEMPLATE = "SUMMARIZE\n{clause}\nSUMMARY:"
DECOMPOSE_TEMPLATE = "DECOMPOSE\n{summary}\nJSON:"
GOOD_SUMMARY = "The Licensee pays the Licensor within 30 days of each invoice."
GOOD_CLAIMS = ["The Licensee pays the Licensor.", "Payment is due 30 days after each invoice."]


class FakeLLM:
    """Scripted LLMClient: a summarize prompt gets a summary, a decompose prompt a JSON list."""

    def __init__(
        self,
        summary: str = GOOD_SUMMARY,
        claims: str | None = None,
        stop_after: int | None = None,
        unique: bool = False,
    ) -> None:
        self.unique = unique
        self.summary = summary
        self.claims = json.dumps(GOOD_CLAIMS) if claims is None else claims
        self.stop_after = stop_after
        self.calls = 0

    def generate(self, request: LLMRequest) -> LLMResponse:
        if self.stop_after is not None and self.calls >= self.stop_after:
            raise BudgetExceededError("daily_call_budget reached")
        self.calls += 1
        summarizing = request.prompt.startswith("SUMMARIZE") or "CLAUSE:" in request.prompt
        text = self.summary if summarizing else self.claims
        if self.unique and summarizing:
            digest = hashlib.sha256(request.prompt.encode()).hexdigest()[:6]
            text += " Ref " + "".join(chr(97 + int(c, 16)) for c in digest) + "."
        return LLMResponse(text=text, model=request.model)


def prompt(name: str, template: str) -> Prompt:
    return Prompt(name, template, hashlib.sha256(template.encode()).hexdigest())


def steps(summarizer: Any, decomposer: Any) -> tuple[Step, Step]:
    return (
        Step(summarizer, prompt("summarize_v1", SUMMARY_TEMPLATE), "local-model"),
        Step(decomposer, prompt("decompose_v1", DECOMPOSE_TEMPLATE), "remote-model"),
    )


def entry(rank: int = 1, split: str = "dev", clause_id: str = "c0001") -> ManifestEntry:
    return ManifestEntry(
        split=split,  # type: ignore[arg-type]
        rank=rank,
        contract_id=f"contract-{split}",
        clause_id=clause_id,
        span=(0, len(CLAUSE)),
        clause_sha256=hashlib.sha256(CLAUSE.encode()).hexdigest(),
        words=len(CLAUSE.split()),
        category="Governing Law",
    )


def jobs(n: int, split: str = "dev") -> list[ClauseJob]:
    """n clauses with distinct text so each one has its own cache keys."""
    out = []
    for i in range(n):
        text = f"{CLAUSE} Clause number {split}{i}."
        e = entry(i + 1, split, f"c{i:04d}")
        out.append(ClauseJob(e, text, (10, 10 + len(text))))
    return out


def pool_row(claim_id: str, split: str = "dev", **over: Any) -> PoolRow:
    base: dict[str, Any] = {
        "claim_id": claim_id, "split": split, "rank": 1, "contract_id": "contract-a",
        "clause_id": "c0001", "clause_sha256": "0" * 64, "clause_span_raw": (3, 90),
        "clause_text": f"CLAUSE-TEXT-{claim_id}", "summary_text": "SECRET-SUMMARY",
        "summary_sentences": 1, "claim_text": f"CLAIM-TEXT-{claim_id}", "used_fallback": False,
        "copy_check": "pass", "copy_check_tokens": (), "summarizer_model": "SECRET-GENERATOR",
        "decomposer_model": "SECRET-DECOMPOSER", "summarize_prompt_sha256": "1" * 64,
        "decompose_prompt_sha256": "2" * 64, "summarize_cache_key": "3" * 64,
        "decompose_cache_key": "4" * 64, "ollama_seed": 42, "ollama_num_ctx": 4096,
    }
    return PoolRow(**{**base, **over})
