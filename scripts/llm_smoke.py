"""One live LLM call through the full stack (cache + budget). Run by hand only.

Takes no text argument: the prompt is a fixed public sentence, so contract text can never
reach a remote backend from this script.
"""

import argparse

from legallens.adapters.budget import BudgetGuard
from legallens.config.settings import ROOT, load_settings
from legallens.domain.models import LLMRequest
from legallens.obs.logging import configure_logging
from legallens.pipeline.llm import active_model, build_llm

PROMPT = (
    "Summarize in one line: The sky appears blue because air scatters "
    "short wavelengths of sunlight."
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gemini", "ollama"), required=True)
    args = parser.parse_args()
    configure_logging()
    settings = load_settings().model_copy(update={"llm_backend": args.backend})
    budget = BudgetGuard(
        settings.max_calls_per_job,
        settings.daily_call_budget,
        ROOT / settings.cache_dir / "budget.sqlite",
    )
    response = build_llm(settings, budget).generate(
        LLMRequest(prompt=PROMPT, model=active_model(settings))
    )
    print(
        f"backend={args.backend} model={response.model} "
        f"length={len(response.text)} cache_hit={budget.job_calls == 0}"
    )


if __name__ == "__main__":
    main()
