"""Prometheus metrics for API, retrieval, LLM generation, guardrails, and evaluation quality.

Labels are low-cardinality enums only (never user text, IDs, or document content).
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)

HTTP_REQUESTS = Counter(
    "risklens_http_requests_total", "HTTP requests", ["method", "endpoint", "status_code"]
)
HTTP_LATENCY = Histogram(
    "risklens_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
    buckets=_LATENCY_BUCKETS,
)
RETRIEVAL_LATENCY = Histogram(
    "risklens_rag_retrieval_duration_seconds",
    "Hybrid retrieval latency",
    ["mode"],
    buckets=_LATENCY_BUCKETS,
)
RETRIEVAL_CACHE = Counter("risklens_rag_retrieval_cache_total", "Retrieval cache", ["result"])
EMPTY_RETRIEVALS = Counter(
    "risklens_rag_empty_retrieval_total", "Retrievals returning zero authorized chunks"
)
LLM_LATENCY = Histogram(
    "risklens_llm_generation_duration_seconds",
    "LLM generation latency",
    ["provider"],
    buckets=_LATENCY_BUCKETS,
)
LLM_TOKENS = Counter(
    "risklens_llm_tokens_total", "LLM tokens (when reported)", ["provider", "kind"]
)
LLM_ERRORS = Counter("risklens_llm_errors_total", "LLM provider errors", ["provider", "error_type"])
LLM_FALLBACKS = Counter("risklens_llm_fallback_total", "Answers produced by the fallback provider")
RAG_OUTCOMES = Counter("risklens_rag_answers_total", "RAG /ask outcomes", ["status"])
ABSTENTIONS = Counter("risklens_rag_abstentions_total", "Abstentions by reason", ["reason"])
CITATION_FAILURES = Counter(
    "risklens_citation_validation_failures_total", "Citation/claim validation failures", ["reason"]
)
GUARDRAIL_TRIGGERS = Counter(
    "risklens_guardrail_triggers_total", "Guardrail triggers", ["guardrail", "stage"]
)
RBAC_DENIALS = Counter("risklens_rbac_denials_total", "RBAC denials", ["reason"])
EVAL_METRIC = Gauge(
    "risklens_eval_metric", "Latest offline evaluation metric", ["suite", "config", "metric"]
)
EVAL_GATE = Gauge("risklens_eval_gate_passed", "1 if the latest evaluation gate passed")
