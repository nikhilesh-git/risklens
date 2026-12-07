"""LLM provider tests with mocked HTTP transports (no model service or API key required)."""

from __future__ import annotations

import json

import httpx
import pytest

from risklens.llm.base import (
    ContextPassage,
    GenerationRequest,
    LLMError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from risklens.llm.extractive import ExtractiveProvider
from risklens.llm.factory import ProviderChain, build_provider
from risklens.llm.ollama import OllamaProvider
from risklens.llm.openai_compatible import OpenAICompatibleProvider
from risklens.llm.testing import ScriptedProvider

REQ = GenerationRequest(
    system="sys",
    user="user",
    question="What is the triage SLA?",
    context=[ContextPassage("DOC_050__sec_3", "Triage SLA is 12 hours.", "Velocity Spike")],
)


def _ollama(handler) -> OllamaProvider:  # type: ignore[no-untyped-def]
    return OllamaProvider(
        "http://ollama:11434", "llama3.2:3b", timeout_s=1, transport=httpx.MockTransport(handler)
    )


def test_ollama_success_reports_tokens_and_uses_json_mode() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": '{"answer": "x", "claims": []}'},
                "prompt_eval_count": 321,
                "eval_count": 45,
            },
        )

    resp = _ollama(handler).generate(REQ)
    assert resp.prompt_tokens == 321 and resp.completion_tokens == 45
    assert resp.provider == "ollama"
    assert seen["format"] == "json" and seen["stream"] is False
    assert seen["options"] == {"temperature": 0.0, "num_predict": 600}  # type: ignore[comparison-overlap]


@pytest.mark.parametrize(
    "exc, expected",
    [
        (httpx.ReadTimeout("slow"), LLMTimeoutError),
        (httpx.ConnectError("refused"), LLMUnavailableError),
    ],
)
def test_ollama_transport_failures_are_typed(exc: Exception, expected: type[Exception]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc

    with pytest.raises(expected):
        _ollama(handler).generate(REQ)


def test_ollama_http_error_and_malformed_body() -> None:
    with pytest.raises(LLMError):
        _ollama(lambda r: httpx.Response(500, json={"error": "boom"})).generate(REQ)
    with pytest.raises(LLMError):
        _ollama(lambda r: httpx.Response(200, content=b"not json")).generate(REQ)


def test_ollama_health_checks_model_is_pulled() -> None:
    ok = _ollama(lambda r: httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]}))
    missing = _ollama(lambda r: httpx.Response(200, json={"models": [{"name": "qwen2.5:0.5b"}]}))
    assert ok.health() is True and missing.health() is False


def test_openai_compatible_provider_success_and_malformed() -> None:
    def ok(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        return httpx.Response(
            200,
            json={
                "model": "m",
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    p = OpenAICompatibleProvider(
        "http://llm/v1", "m", api_key="test-key", transport=httpx.MockTransport(ok)
    )
    assert p.generate(REQ).prompt_tokens == 10
    bad = OpenAICompatibleProvider(
        "http://llm/v1", "m", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    )
    with pytest.raises(LLMError):
        bad.generate(REQ)


def test_provider_chain_falls_back_and_labels_it() -> None:
    chain = ProviderChain(ScriptedProvider([LLMTimeoutError("t")]), ExtractiveProvider())
    resp = chain.generate(REQ)
    assert resp.fallback_used is True
    assert resp.primary_error == "timeout"
    assert resp.provider == "extractive"  # never presented as LLM output
    no_fallback = ProviderChain(ScriptedProvider([LLMUnavailableError("down")]), None)
    with pytest.raises(LLMUnavailableError):
        no_fallback.generate(REQ)


def test_extractive_provider_is_deterministic_and_grounded() -> None:
    a = ExtractiveProvider().generate(REQ).text
    b = ExtractiveProvider().generate(REQ).text
    assert a == b
    payload = json.loads(a)
    assert payload["claims"][0]["citations"] == ["DOC_050__sec_3"]
    assert payload["claims"][0]["statement"] == "Triage SLA is 12 hours."


def test_unknown_provider_rejected() -> None:
    with pytest.raises(ValueError):
        build_provider("not-a-provider")
