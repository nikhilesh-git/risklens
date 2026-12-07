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


# ---------------------------------------------------------------------------
# /ask, /evaluate, /retrieve extensions, structured errors
# ---------------------------------------------------------------------------


class AskRequest(BaseModel):
    """Grounded policy question. ``role`` is validated (fail closed) by the API, not by the
    schema, so missing or unknown roles produce an audited 403 rather than a 422."""

    question: str = Field(..., min_length=3, max_length=1000)
    user_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._@-]+$")
    role: str | None = Field(default=None, max_length=64)
    conversation_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)


class CitationOut(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    version: str
    effective_date: str
    department: str
    product: str


class ClaimOut(BaseModel):
    statement: str
    citations: list[str]
    supported: bool
    support_score: float


class RetrievedRefOut(BaseModel):
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    title: str
    section: str


class ConflictOut(BaseModel):
    topic: str
    current_doc_id: str
    current_version: str
    superseded: list[dict[str, str]]


class EvidenceOut(BaseModel):
    confidence: Literal["high", "medium", "low", "none"]
    query_coverage: float | None = None
    groundedness: float | None = None
    claims_total: int = 0
    claims_supported: int = 0
    claims_removed: int = 0
    invalid_citations: int = 0
    conflicts: list[ConflictOut] = Field(default_factory=list)


class AskResponse(BaseModel):
    request_id: str
    status: Literal["answered", "abstained", "blocked", "denied", "error"]
    answer: str
    abstain_reason: str | None = None
    claims: list[ClaimOut]
    citations: list[CitationOut]
    retrieved: list[RetrievedRefOut]
    evidence: EvidenceOut
    guardrails: list[str]
    metadata: dict[str, object]


class AuthorizationFilterOut(BaseModel):
    role: str
    allowed_access_levels: list[str]
    unfiltered_top_k: int
    filtered_out_count: int
    filtered_access_levels: dict[str, int]


class RetrieveResponseV2(RetrieveResponse):
    """Backward-compatible /retrieve response with ranking and RBAC filtering details."""

    ranking: dict[str, object] = Field(default_factory=dict)
    authorization: AuthorizationFilterOut | None = None


class EvaluateRequest(BaseModel):
    action: Literal["run", "latest", "status"] = "latest"
    role: str | None = Field(default=None, max_length=64)
    job_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    with_ollama: bool = False


class EvaluateResponse(BaseModel):
    job_id: str | None = None
    status: Literal["queued", "running", "succeeded", "failed", "available", "not_found"]
    gate_passed: bool | None = None
    summary: dict[str, object] | None = None
    message: str | None = None


class HealthResponseV2(HealthResponse):
    dependencies: dict[str, dict[str, object]] = Field(default_factory=dict)
    auth_mode: str = "dev_header"
    policy_source: str | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
