"""Builds the verifier and the replay LLM steps for the ablation. Heavy imports stay lazy."""

from legallens.config.prompts import load_prompt
from legallens.config.settings import Settings
from legallens.domain.models import Label
from legallens.evaluation.verify import NLI_DIR, THRESHOLDS, pinned_revision
from legallens.pipeline.claim_pool import Step
from legallens.pipeline.llm import build_local_budget, build_replay_llm
from legallens.pipeline.regenerate import RegenSteps
from legallens.stages.regenerate.loop import Verify
from legallens.stages.verify.thresholds import VerifierConfig, load_config
from legallens.stages.verify.verifier import verify_claim


def load_verifier() -> tuple[VerifierConfig, Verify]:
    """Tuned thresholds (refused if absent) and the local NLI scorer. No network."""
    from legallens.adapters.nli_hf import HfNli  # heavy import, only when a real run happens

    cfg = load_config(THRESHOLDS, pinned_revision())
    scorer = HfNli(NLI_DIR).score

    def verify(clause: str, claim: str) -> Label:
        return verify_claim(claim, clause, scorer, cfg.thresholds, cfg.window_words).label

    return cfg, verify


def replay_steps(settings: Settings) -> RegenSteps:
    """Cache only: a missing answer raises CacheMissError and nothing is charged."""
    llm = build_replay_llm(settings, build_local_budget(settings))
    return RegenSteps(
        Step(llm, load_prompt("regenerate_v1"), settings.ollama_model),
        Step(llm, load_prompt("decompose_v1"), settings.llm_model),
    )
