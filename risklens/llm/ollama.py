"""Local Ollama chat provider (no paid API required)."""

from __future__ import annotations

import time

import httpx

from risklens.llm.base import (
    GenerationRequest,
    LLMError,
    LLMResponse,
    LLMTimeoutError,
    LLMUnavailableError,
)


class OllamaProvider:
    """Calls Ollama's ``/api/chat`` with JSON-mode output and deterministic sampling."""

    name = "ollama"

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport)

    def generate(self, request: GenerationRequest) -> LLMResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "stream": False,
            "options": {"temperature": request.temperature, "num_predict": request.max_tokens},
        }
        if request.json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        try:
            resp = self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
            body = resp.json()
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"Ollama request exceeded {self.timeout_s}s") from exc
        except httpx.ConnectError as exc:
            raise LLMUnavailableError("Ollama endpoint is unreachable") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama returned HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise LLMError("Ollama request failed") from exc

        content = (body.get("message") or {}).get("content", "")
        if not isinstance(content, str):
            raise LLMError("Ollama response missing message content")
        return LLMResponse(
            text=content,
            provider=self.name,
            model=str(body.get("model", self.model)),
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
            latency_s=time.perf_counter() - t0,
        )

    def health(self) -> bool:
        try:
            r = self._client.get("/api/tags", timeout=2.0)
            if r.status_code != 200:
                return False
            names = {m.get("name", "") for m in r.json().get("models", [])}
            return any(n == self.model or n.split(":")[0] == self.model for n in names)
        except (httpx.HTTPError, ValueError):
            return False
