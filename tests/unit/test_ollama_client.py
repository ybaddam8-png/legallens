import json

import httpx
import pytest

from legallens.adapters.ollama_client import OllamaClient
from legallens.domain.errors import LLMBackendError
from legallens.domain.models import LLMRequest

REQUEST = LLMRequest(prompt="public sentence", model="qwen2.5:3b")


def _client(handler: httpx.MockTransport) -> OllamaClient:
    http = httpx.Client(transport=handler, base_url="http://ollama.test")
    return OllamaClient("http://ollama.test", seed=42, num_ctx=4096, client=http)


def test_request_is_non_streaming_deterministic_and_sized() -> None:
    seen: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"response": "answer", "model": "qwen2.5:3b"})

    response = _client(httpx.MockTransport(handle)).generate(REQUEST)
    assert (response.text, response.model) == ("answer", "qwen2.5:3b")
    assert seen[0]["stream"] is False and seen[0]["model"] == "qwen2.5:3b"
    assert seen[0]["options"] == {"temperature": 0, "seed": 42, "num_ctx": 4096}


def test_http_error_maps_to_backend_error_without_text() -> None:
    client = _client(httpx.MockTransport(lambda r: httpx.Response(500, text="boom")))
    with pytest.raises(LLMBackendError, match="HTTP 500") as info:
        client.generate(REQUEST)
    assert "public sentence" not in str(info.value)


def test_connection_refused_maps_to_backend_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMBackendError, match="ConnectError"):
        _client(httpx.MockTransport(refuse)).generate(REQUEST)


def test_malformed_body_maps_to_backend_error() -> None:
    client = _client(httpx.MockTransport(lambda r: httpx.Response(200, json={"x": 1})))
    with pytest.raises(LLMBackendError, match="malformed"):
        client.generate(REQUEST)
