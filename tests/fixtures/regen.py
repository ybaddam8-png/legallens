import json
from collections.abc import Sequence

from legallens.config.prompts import Prompt
from legallens.domain.models import Label, LLMRequest, LLMResponse
from legallens.pipeline.claim_pool import Step
from legallens.pipeline.regenerate import RegenSteps
from legallens.stages.claims.records import PoolRow
from tests.fixtures.claim_pool import pool_row, prompt

REGEN_TEMPLATE = "REGENERATE\n{clause}\n{summary}\n{claims}\nNEW:"
DECOMPOSE_TEMPLATE = "DECOMPOSE\n{summary}\nJSON:"
CLAUSES = {"A": "Clause A text about payment.", "B": "Clause B text about notice."}


def verdict(clause: str, claim: str) -> Label:
    if "bad" in claim:
        return Label.UNSUPPORTED
    return Label.ABSTAIN if "unsure" in claim else Label.SUPPORTED


def clause_rows(name: str, claims: Sequence[str], split: str = "eval") -> list[PoolRow]:
    return [
        pool_row(f"cl-{name}{i}", split, clause_id=f"c{name}", clause_sha256=name.lower() * 64,
                 clause_text=CLAUSES[name], summary_text=f"summary {name}", claim_text=claim)
        for i, claim in enumerate(claims)
    ]


class ScriptLLM:
    """A REGENERATE prompt gets the next summary, a DECOMPOSE prompt the next JSON list."""

    def __init__(self, summaries: Sequence[str], claims: Sequence[Sequence[str]]) -> None:
        self.summaries, self.claims = list(summaries), [list(c) for c in claims]
        self.prompts: list[str] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.prompts.append(request.prompt)
        if request.prompt.startswith("REGENERATE"):
            return LLMResponse(text=self.summaries.pop(0), model=request.model)
        return LLMResponse(text=json.dumps(self.claims.pop(0)), model=request.model)


def regen_steps(llm: object) -> RegenSteps:
    gen: Prompt = prompt("regenerate_v1", REGEN_TEMPLATE)
    dec: Prompt = prompt("decompose_v1", DECOMPOSE_TEMPLATE)
    return RegenSteps(Step(llm, gen, "local-model"), Step(llm, dec, "remote-model"))  # type: ignore[arg-type]
