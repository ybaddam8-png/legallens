import httpx

from legallens.domain.errors import LLMBackendError
from legallens.domain.models import LLMRequest, LLMResponse

TIMEOUT_S = 120.0


class OllamaClient:
    """LLMClient over Ollama's local HTTP API (/api/generate). Streaming off, temperature 0.

    No retries: the server is local, so a failure is a setup problem, not a transient one.
    num_ctx is set explicitly because Ollama silently truncates prompts beyond its window.

    Known gap: temperature, seed and num_ctx are forced here and are not part of the cache key
    (request.params), so changing random_seed or ollama_num_ctx does not invalidate cached answers.
    """

    def __init__(
        self, base_url: str, seed: int, num_ctx: int, client: httpx.Client | None = None
    ) -> None:
        self._options = {"temperature": 0, "seed": seed, "num_ctx": num_ctx}
        self._http = client or httpx.Client(base_url=base_url, timeout=TIMEOUT_S)

    def generate(self, request: LLMRequest) -> LLMResponse:
        body = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "options": self._options,
        }
        try:
            response = self._http.post("/api/generate", json=body)
            response.raise_for_status()
            text = response.json()["response"]
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            raise LLMBackendError(f"ollama {request.model}: HTTP {status}") from None
        except httpx.HTTPError as exc:
            raise LLMBackendError(f"ollama {request.model}: {type(exc).__name__}") from None
        except (KeyError, ValueError):
            raise LLMBackendError(f"ollama {request.model}: malformed response") from None
        return LLMResponse(text=text, model=request.model)
