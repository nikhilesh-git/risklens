"""OpenAI-compatible chat-completions provider (vLLM, LM Studio, llama.cpp server, hosted APIs).

Optional: never required by the test suite. The API key is read only from the environment.
"""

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


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, headers=headers, transport=transport
        )
        self.timeout_s = timeout_s

    def generate(self, request: GenerationRequest) -> LLMResponse:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        try:
            resp = self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(f"LLM request exceeded {self.timeout_s}s") from exc
        except httpx.ConnectError as exc:
            raise LLMUnavailableError("LLM endpoint is unreachable") from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"LLM endpoint returned HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response was malformed") from exc
        usage = body.get("usage") or {}
        return LLMResponse(
            text=str(content or ""),
            provider=self.name,
            model=str(body.get("model", self.model)),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_s=time.perf_counter() - t0,
        )

    def health(self) -> bool:
        try:
            return self._client.get("/models", timeout=2.0).status_code == 200
        except httpx.HTTPError:
            return False
