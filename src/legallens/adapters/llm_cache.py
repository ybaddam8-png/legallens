import hashlib
import json
import os
from pathlib import Path

import structlog

from legallens.adapters.budget import BudgetGuard
from legallens.domain.errors import CacheMissError
from legallens.domain.models import LLMRequest, LLMResponse
from legallens.domain.ports import LLMClient

log = structlog.get_logger()


def cache_key(request: LLMRequest) -> str:
    """sha256 over canonical JSON of prompt, model, params; a changed prompt file is a new key."""
    payload = json.dumps(
        {"prompt": request.prompt, "model": request.model, "params": request.params},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class LLMCache:
    """File store: <root>/<key[:2]>/<key>.json. Local only; may hold contract text, never logged."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def _path(self, key: str) -> Path:
        return self._root / key[:2] / f"{key}.json"

    def get(self, key: str) -> LLMResponse | None:
        path = self._path(key)
        return LLMResponse.model_validate_json(path.read_text()) if path.exists() else None

    def put(self, key: str, response: LLMResponse) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(response.model_dump_json())
        os.replace(tmp, path)


class CachedLLM:
    """LLMClient that serves from cache. With no inner client it is replay-only."""

    def __init__(
        self, cache: LLMCache, budget: BudgetGuard, inner: LLMClient | None = None
    ) -> None:
        self._cache = cache
        self._budget = budget
        self._inner = inner

    def generate(self, request: LLMRequest) -> LLMResponse:
        key = cache_key(request)
        if (hit := self._cache.get(key)) is not None:
            log.info("llm_cache", outcome="hit", key=key[:12])
            _log_model_mismatch(request, hit)
            return hit
        if self._inner is None:
            log.info("llm_cache", outcome="replay_miss", key=key[:12])
            raise CacheMissError(key)
        self._budget.charge()
        response = self._inner.generate(request)
        self._cache.put(key, response)
        log.info("llm_cache", outcome="live", key=key[:12])
        _log_model_mismatch(request, response)
        return response


def _log_model_mismatch(request: LLMRequest, response: LLMResponse) -> None:
    """A fallback answer is cached under the requested model's key; make the mix visible."""
    if response.model != request.model:
        log.warning("llm_model_mismatch", requested=request.model, served=response.model)
