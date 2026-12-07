"""Provider-agnostic LLM interface used by the RAG answer pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


class LLMError(Exception):
    """Base class for provider failures. Messages never include prompts or context."""

    error_type = "provider_error"


class LLMTimeoutError(LLMError):
    error_type = "timeout"


class LLMUnavailableError(LLMError):
    error_type = "unavailable"


@dataclass(frozen=True)
class ContextPassage:
    """One authorized, screened context passage (structured, for non-prompt providers)."""

    chunk_id: str
    text: str
    title: str = ""


@dataclass
class GenerationRequest:
    system: str
    user: str
    question: str
    context: list[ContextPassage] = field(default_factory=list)
    # Processed retrieval query (question + glossary expansions); used by extractive scoring.
    search_terms: str = ""
    # query stem -> glossary synonym stems (from QueryProcessor) for synonym-aware scoring.
    term_synonyms: dict[str, set[str]] = field(default_factory=dict)
    # Terms that only identify which document was asked about (e.g. its title words).
    exclude_terms: set[str] = field(default_factory=set)
    # True when the user explicitly named >= 2 documents (comparison): parallel rules from
    # those documents are all wanted, so cross-document template de-duplication is skipped.
    compare_documents: bool = False
    max_tokens: int = 600
    temperature: float = 0.0
    json_mode: bool = True


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    fallback_used: bool = False
    primary_error: str | None = None


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, request: GenerationRequest) -> LLMResponse: ...

    def health(self) -> bool: ...
