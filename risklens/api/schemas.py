"""Pydantic v2 request and response schemas for RiskLens FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ScoreItemInput(BaseModel):
    """Single loan application scoring input (combines precomputed + on-the-fly fields)."""

    application_id: str = Field(..., min_length=2, max_length=64)
    customer_id: str = Field(..., min_length=2, max_length=64)
    loan_amount: float = Field(..., gt=0.0, le=1_000_000.0)
    loan_term_months: Literal[12, 24, 36, 48, 60] = 36
    ip_region: Literal["NE", "SE", "MW", "SW", "W"] = "NE"
    recent_tx_count_1h: int = Field(default=0, ge=0, le=1000)
    recent_tx_amount_1h: float = Field(default=0.0, ge=0.0, le=500_000.0)


class BatchScoreRequest(BaseModel):
    """Batch scoring request payload."""

    items: list[ScoreItemInput] = Field(..., min_length=1, max_length=500)


class ScoreItemOutput(BaseModel):
    application_id: str
    customer_id_masked: str
    default_probability: float
    fraud_probability: float
    decision: Literal["approve", "manual_review", "decline"]
    graph_is_ring_member: int
    feature_source: str


class ScoreResponse(BaseModel):
    request_id: str
    count: int
    latency_ms: float
    results: list[ScoreItemOutput]


class RetrieveRequest(BaseModel):
    """Policy/SOP retrieval request with caller RBAC role."""

    query: str = Field(..., min_length=2, max_length=500)
    role: Literal[
        "public_internal",
        "collections_agent",
        "underwriter",
        "fraud_investigator",
        "admin",
    ] = "public_internal"
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    product: Literal["personal_loan", "credit_card", "bnpl", "all"] | None = None
    department: Literal["credit_risk", "fraud_ops", "collections", "compliance"] | None = None
    prompt_version: Literal["v1.0", "v1.1"] = "v1.0"
    use_ollama: bool = False


class RetrieveChunkOut(BaseModel):
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    title: str
    product: str
    department: str
    access_level: str
    version: str
    section: str
    text: str


class RetrieveResponse(BaseModel):
    request_id: str
    role: str
    mode: str
    latency_ms: float
    answer: str
    citations: list[str]
    prompt_version: str
    generation_backend: str
    chunks: list[RetrieveChunkOut]


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    models_loaded: dict[str, str]
    policy_chunks_indexed: int
