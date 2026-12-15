import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
import structlog
from google import genai
from google.genai import errors, types
from pydantic import SecretStr

from legallens.domain.errors import LLMBackendError
from legallens.domain.models import LLMRequest, LLMResponse

log = structlog.get_logger()

RETRY_SLEEP_S = 2.0
TIMEOUT_MS = 60_000
_CONFIG = types.GenerateContentConfig(temperature=0)


class Pacer:
    """Minimum gap between the START of consecutive real calls; one clock for all of them.

    The first call never waits. `sleep` is also used for the retry backoff, so one fake
    covers all waiting in tests.

    ponytail: per process and not thread-safe; a persisted timestamp and a lock if several
    processes or threads share the quota.
    """

    def __init__(
        self,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_s = min_interval_s
        self.sleep = sleep
        self._clock = clock
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.min_interval_s - (self._clock() - self._last)
            if remaining > 0:
                self.sleep(remaining)
        self._last = self._clock()


class GenerateContent(Protocol):
    def generate_content(
        self, *, model: str, contents: str, config: types.GenerateContentConfig
    ) -> Any: ...


def _retryable(exc: errors.APIError) -> bool:
    return exc.code == 429 or exc.code >= 500


class GeminiClient:
    """LLMClient over google-genai. Temperature 0. At most 3 real calls per generate.

    429 on the primary goes straight to the fallback model; 5xx retries the primary once, then
    tries the fallback once. Any other error raises LLMBackendError at once. The first call is
    charged by CachedLLM; every extra call is charged through `charge` before it is made.
    Every real call (primary, retry, fallback) waits on the shared `pacer` first.

    Known gap: temperature is forced here and is not part of the cache key (request.params).
    """

    def __init__(
        self,
        models: GenerateContent,
        fallback_model: str,
        charge: Callable[[], None],
        pacer: Pacer,
    ) -> None:
        self._models = models
        self._fallback = fallback_model
        self._charge = charge
        self._pacer = pacer
        self._client: genai.Client | None = None

    @classmethod
    def from_key(
        cls,
        api_key: SecretStr,
        fallback_model: str,
        charge: Callable[[], None],
        min_interval_s: float,
    ) -> "GeminiClient":
        client = genai.Client(
            api_key=api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )
        adapter = cls(client.models, fallback_model, charge, Pacer(min_interval_s))
        adapter._client = client  # genai.Client closes its transport in __del__
        return adapter

    def generate(self, request: LLMRequest) -> LLMResponse:
        try:
            return self._attempt(request.model, request)
        except errors.APIError as exc:
            self._raise_unless_retryable(request.model, exc)
            server_error = exc.code != 429
        if server_error and (response := self._retry_primary(request)) is not None:
            return response
        self._charge()
        try:
            return self._attempt(self._fallback, request)
        except errors.APIError as exc:
            raise _backend_error(self._fallback, exc) from None

    def _retry_primary(self, request: LLMRequest) -> LLMResponse | None:
        """One retry of the primary after a 5xx. None means: go to the fallback."""
        self._pacer.sleep(RETRY_SLEEP_S)
        self._charge()
        try:
            return self._attempt(request.model, request)
        except errors.APIError as exc:
            self._raise_unless_retryable(request.model, exc)
            return None

    def _raise_unless_retryable(self, model: str, exc: errors.APIError) -> None:
        log.warning("gemini_error", model=model, code=exc.code, status=exc.status)
        if not _retryable(exc):
            raise _backend_error(model, exc) from None

    def _attempt(self, model: str, request: LLMRequest) -> LLMResponse:
        self._pacer.wait()
        try:
            response = self._models.generate_content(
                model=model, contents=request.prompt, config=_CONFIG
            )
        except httpx.HTTPError as exc:
            raise LLMBackendError(f"gemini {model}: {type(exc).__name__}") from None
        text = response.text
        if not text:
            raise LLMBackendError(f"gemini {model}: empty response")
        return LLMResponse(text=text, model=model)


def _backend_error(model: str, exc: errors.APIError) -> LLMBackendError:
    return LLMBackendError(f"gemini {model}: {exc.code} {exc.status}")
