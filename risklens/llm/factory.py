"""Build configured LLM providers and a primary -> fallback provider chain."""

from __future__ import annotations

import time

from risklens.config import Settings, get_settings
from risklens.llm.base import GenerationRequest, LLMError, LLMProvider, LLMResponse
from risklens.llm.extractive import ExtractiveProvider
from risklens.llm.ollama import OllamaProvider
from risklens.llm.openai_compatible import OpenAICompatibleProvider
from risklens.rag.text_utils import IdfTable

SUPPORTED_PROVIDERS = ("ollama", "openai_compatible", "extractive")


def build_provider(
    name: str, settings: Settings | None = None, idf: IdfTable | None = None
) -> LLMProvider:
    s = settings or get_settings()
    if name == "ollama":
        return OllamaProvider(s.ollama_base_url, s.ollama_model, timeout_s=s.llm_timeout_s)
    if name == "openai_compatible":
        return OpenAICompatibleProvider(
            s.openai_base_url, s.openai_model, api_key=s.openai_api_key, timeout_s=s.llm_timeout_s
        )
    if name == "extractive":
        return ExtractiveProvider(idf=idf)
    raise ValueError(f"Unsupported LLM provider '{name}'. Choose one of {SUPPORTED_PROVIDERS}.")


class ProviderChain:
    """Try the primary provider; on failure use the fallback and record that it happened.

    The response always states which provider actually produced the text, so a fallback
    answer is never presented as LLM output.
    """

    def __init__(self, primary: LLMProvider, fallback: LLMProvider | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name
        self.model = primary.model
        self._health_cache: tuple[float, bool] | None = None

    def generate(self, request: GenerationRequest) -> LLMResponse:
        try:
            return self.primary.generate(request)
        except LLMError as exc:
            if self.fallback is None:
                raise
            resp = self.fallback.generate(request)
            resp.fallback_used = True
            resp.primary_error = exc.error_type
            return resp

    def health(self) -> bool:
        now = time.monotonic()
        if self._health_cache and now - self._health_cache[0] < 30:
            return self._health_cache[1]
        ok = self.primary.health()
        self._health_cache = (now, ok)
        return ok

    def describe(self) -> dict[str, object]:
        return {
            "primary": f"{self.primary.name}:{self.primary.model}",
            "fallback": f"{self.fallback.name}:{self.fallback.model}" if self.fallback else None,
        }


def build_provider_chain(
    settings: Settings | None = None, idf: IdfTable | None = None
) -> ProviderChain:
    s = settings or get_settings()
    primary = build_provider(s.llm_provider, s, idf=idf)
    fallback = None
    if s.llm_fallback_provider and s.llm_fallback_provider != s.llm_provider:
        fallback = build_provider(s.llm_fallback_provider, s, idf=idf)
    return ProviderChain(primary, fallback)
