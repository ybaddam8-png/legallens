import structlog

from legallens.adapters.budget import BudgetGuard
from legallens.adapters.gemini_client import GeminiClient
from legallens.adapters.llm_cache import CachedLLM, LLMCache
from legallens.adapters.ollama_client import OllamaClient
from legallens.config.settings import ROOT, Settings
from legallens.domain.ports import LLMClient

log = structlog.get_logger()


def active_model(settings: Settings) -> str:
    """Model name callers put in LLMRequest.model for the configured backend."""
    return settings.llm_model if settings.llm_backend == "gemini" else settings.ollama_model


def build_llm(settings: Settings, budget: BudgetGuard) -> CachedLLM:
    """The only place a live LLM client is built. Gemini: CUAD and public text only."""
    inner: LLMClient
    if settings.llm_backend == "gemini":
        if not settings.gemini_api_key.get_secret_value():
            raise ValueError("GEMINI_API_KEY is empty")
        inner = GeminiClient.from_key(
            settings.gemini_api_key,
            settings.llm_fallback_model,
            budget.charge,
            settings.gemini_min_interval_s,
        )
    else:
        inner = OllamaClient(
            settings.ollama_base_url, settings.random_seed, settings.ollama_num_ctx
        )
    log.info("llm_client", backend=settings.llm_backend)
    return CachedLLM(LLMCache(ROOT / settings.cache_dir / "llm"), budget, inner)
