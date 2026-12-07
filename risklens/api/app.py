"""FastAPI serving application for real-time scoring and RBAC policy retrieval."""

from __future__ import annotations

import json
import pickle
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException

from risklens.api.audit import (
    record_ask,
    record_audit_event,
    record_eval_run,
    record_security_event,
)
from risklens.api.auth import Authenticator, AuthError, Principal
from risklens.api.schemas import (
    AskRequest,
    AskResponse,
    AuthorizationFilterOut,
    BatchScoreRequest,
    CitationOut,
    ClaimOut,
    ConflictOut,
    EvaluateRequest,
    EvaluateResponse,
    EvidenceOut,
    HealthResponseV2,
    RetrieveChunkOut,
    RetrievedRefOut,
    RetrieveRequest,
    RetrieveResponseV2,
    ScoreItemInput,
    ScoreItemOutput,
    ScoreResponse,
)
from risklens.config import get_settings
from risklens.db import ensure_schema, get_engine
from risklens.guardrails.events import SecurityEvent, log_security_event
from risklens.guardrails.injection import PromptInjectionDetector
from risklens.guardrails.pii import SensitiveDataMasker, fingerprint, safe_log_summary
from risklens.llm.extractive import ExtractiveProvider
from risklens.llm.factory import build_provider_chain
from risklens.logging_utils import correlation_id_var, get_logger
from risklens.monitoring import metrics as m
from risklens.privacy import mask_identifier
from risklens.rag.chunker import build_chunks
from risklens.rag.pipeline import PipelineConfig, RAGPipeline
from risklens.rag.prompts import generate_grounded_answer
from risklens.rag.retriever import HybridPolicyRetriever

logger = get_logger("risklens.api")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
EVAL_ROLES = frozenset({"admin"})


class ServingState:
    """In-memory runtime state holding models, precomputed customer/graph lookups, and RAG index."""

    def __init__(
        self,
        database_url: str | None = None,
        processed_dir: Path | None = None,
        artifact_dir: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.proc_dir = processed_dir or settings.resolved_processed_dir
        self.art_dir = artifact_dir or settings.resolved_artifact_dir
        self.data_dir = settings.resolved_data_dir

        self.engine = get_engine(database_url)
        ensure_schema(self.engine)

        self.models: dict[str, dict[str, Any]] = {}
        self._load_models()

        self.customer_lookup: dict[str, dict[str, Any]] = {}
        self.graph_lookup: dict[str, dict[str, Any]] = {}
        self.latest_feature_lookup: dict[str, dict[str, Any]] = {}
        self._load_precomputed_features()

        self.retriever: HybridPolicyRetriever | None = None
        self.chunk_count: int = 0
        self.policy_source: str | None = None
        self._load_policy_retriever()

        self.masker = SensitiveDataMasker()
        self.detector = PromptInjectionDetector(threshold=settings.injection_block_threshold)
        self.authenticator = Authenticator()
        self.pipeline: RAGPipeline | None = None
        self.llm_chain = None
        if self.retriever is not None:
            pipeline_cfg = PipelineConfig(
                top_k=settings.rag_top_k,
                max_context_chunks=settings.rag_max_context_chunks,
                max_context_chars=settings.rag_max_context_chars,
                min_query_coverage=settings.rag_min_query_coverage,
                min_groundedness=settings.rag_min_groundedness,
                max_tokens=settings.llm_max_tokens,
                temperature=settings.llm_temperature,
            )
            # Build the pipeline first so the extractive fallback shares its IDF table, then
            # attach the configured provider chain (primary -> fallback).
            self.pipeline = RAGPipeline(
                self.retriever,
                provider=ExtractiveProvider(),
                config=pipeline_cfg,
                masker=self.masker,
                detector=self.detector,
                security_sink=self.persist_security_event,
            )
            self.llm_chain = build_provider_chain(settings, idf=self.pipeline.idf)
            self.pipeline.provider = self.llm_chain

        self.eval_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-eval")
        self.eval_jobs: dict[str, dict[str, Any]] = {}
        self.eval_lock = threading.Lock()

    def persist_security_event(self, event: SecurityEvent) -> None:
        try:
            record_security_event(self.engine, event)
        except Exception:  # noqa: BLE001 - never fail a request because auditing failed
            logger.error("Failed to persist security event")

    def _load_models(self) -> None:
        models_dir = self.art_dir / "models"
        for key, candidates in [
            ("default", ["default_lgbm.pkl"]),
            ("fraud", ["fraud_lgbm_with_graph.pkl", "fraud_lgbm_baseline.pkl"]),
        ]:
            for fname in candidates:
                path = models_dir / fname
                if path.exists():
                    with path.open("rb") as f:
                        self.models[key] = pickle.load(f)
                    break

    def _load_precomputed_features(self) -> None:
        cust_path = self.proc_dir / "customers.parquet"
        if cust_path.exists():
            cdf = pd.read_parquet(cust_path)[["customer_id", "income_annual", "region"]]
            self.customer_lookup = cdf.set_index("customer_id").to_dict(orient="index")

        graph_path = self.art_dir / "graph" / "customer_graph_features.parquet"
        if graph_path.exists():
            gdf = pd.read_parquet(graph_path)
            self.graph_lookup = gdf.set_index("customer_id").to_dict(orient="index")

        feat_path = self.proc_dir / "features_with_graph.parquet"
        if not feat_path.exists():
            feat_path = self.proc_dir / "features.parquet"
        if feat_path.exists():
            fdf = pd.read_parquet(feat_path)
            fdf_latest = fdf.sort_values("application_timestamp").drop_duplicates(
                "customer_id", keep="last"
            )
            self.latest_feature_lookup = fdf_latest.set_index("customer_id").to_dict(orient="index")

    def _load_policy_retriever(self) -> None:
        pol_path = self.proc_dir / "policy_documents.parquet"
        if not pol_path.exists():
            pol_path = self.data_dir / "policy_documents.parquet"
        if pol_path.exists():
            policies_df = pd.read_parquet(pol_path)
            self.policy_source = str(pol_path.name)
        else:
            # Fresh deployments: index the deterministic synthetic SOP corpus so /ask and
            # /retrieve work before the full data pipeline has been run.
            from data.generate_synthetic import _generate_policies

            policies_df = _generate_policies()
            self.policy_source = "generated_default_sops"
        chunks = build_chunks(policies_df, strategy="section_aware")
        self.retriever = HybridPolicyRetriever(
            chunks,
            prefer_pretrained=True,
            local_files_only=True,
            cache_size=get_settings().rag_cache_size,
        )
        self.chunk_count = len(chunks)

    def build_feature_row(self, item: ScoreItemInput) -> dict[str, float]:
        """Combine precomputed offline features with on-the-fly application & velocity inputs."""
        pre = self.latest_feature_lookup.get(item.customer_id, {})
        cust = self.customer_lookup.get(item.customer_id, {})
        graph = self.graph_lookup.get(item.customer_id, {})

        income = float(pre.get("income_annual", cust.get("income_annual", 60000.0)))
        home_region = str(cust.get("region", item.ip_region))
        tx_count_30d = int(pre.get("tx_count_30d", 0)) + item.recent_tx_count_1h
        tx_spend_30d = float(pre.get("tx_spend_30d", 0.0)) + item.recent_tx_amount_1h
        tx_count_90d = int(pre.get("tx_count_90d", 0)) + item.recent_tx_count_1h
        tx_spend_90d = float(pre.get("tx_spend_90d", 0.0)) + item.recent_tx_amount_1h
        velocity = (tx_count_30d / (tx_count_90d / 3.0)) if tx_count_90d > 0 else 0.0

        row: dict[str, float] = {
            "income_annual": income,
            "loan_amount": float(item.loan_amount),
            "loan_term_months": float(item.loan_term_months),
            "loan_to_income_ratio": float(item.loan_amount) / max(income, 1.0),
            "ip_region_mismatch": 1.0 if item.ip_region != home_region else 0.0,
            "tx_count_30d": float(tx_count_30d),
            "tx_spend_30d": float(tx_spend_30d),
            "tx_count_90d": float(tx_count_90d),
            "tx_spend_90d": float(tx_spend_90d),
            "tx_velocity_ratio_30d_90d": float(velocity),
            "tx_high_risk_mcc_ratio_90d": float(pre.get("tx_high_risk_mcc_ratio_90d", 0.0)),
            "tx_intl_ratio_90d": float(pre.get("tx_intl_ratio_90d", 0.0)),
            "tx_distinct_devices_90d": float(pre.get("tx_distinct_devices_90d", 1.0)),
            "days_since_last_tx": (
                0.0 if item.recent_tx_count_1h > 0 else float(pre.get("days_since_last_tx", 999.0))
            ),
            "credit_score": float(pre.get("credit_score", 660.0)),
            "credit_utilization": float(pre.get("credit_utilization", 0.35)),
            "delinquency_30d_count": float(pre.get("delinquency_30d_count", 0.0)),
            "delinquency_90d_count": float(pre.get("delinquency_90d_count", 0.0)),
            "inquiries_6m": float(pre.get("inquiries_6m", 1.0)),
            "debt_to_income_ratio": float(pre.get("debt_to_income_ratio", 0.25)),
            "delinquency_trend_30d": float(pre.get("delinquency_trend_30d", 0.0)),
            "crm_contact_count_90d": float(pre.get("crm_contact_count_90d", 0.0)),
            "crm_max_severity_90d": float(pre.get("crm_max_severity_90d", 0.0)),
            "graph_component_size": float(
                graph.get("graph_component_size", pre.get("graph_component_size", 1))
            ),
            "graph_customer_degree": float(
                graph.get("graph_customer_degree", pre.get("graph_customer_degree", 3))
            ),
            "graph_shared_device_count": float(
                graph.get("graph_shared_device_count", pre.get("graph_shared_device_count", 0))
            ),
            "graph_shared_phone_count": float(
                graph.get("graph_shared_phone_count", pre.get("graph_shared_phone_count", 0))
            ),
            "graph_shared_address_count": float(
                graph.get("graph_shared_address_count", pre.get("graph_shared_address_count", 0))
            ),
            "graph_is_ring_member": float(
                graph.get("graph_is_ring_member", pre.get("graph_is_ring_member", 0))
            ),
        }
        return row


def _error(status: int, code: str, message: str, request_id: str | None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
        headers={"X-Request-ID": request_id} if request_id else None,
    )


def create_app(
    database_url: str | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    lazy: bool = False,
) -> FastAPI:
    """Construct and configure the RiskLens FastAPI application."""
    state_holder: dict[str, ServingState] = {}
    init_lock = threading.Lock()

    def _get_state() -> ServingState:
        with init_lock:
            if "state" not in state_holder:
                state_holder["state"] = ServingState(
                    database_url=database_url,
                    processed_dir=processed_dir,
                    artifact_dir=artifact_dir,
                )
        return state_holder["state"]

    if not lazy:
        _get_state()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_state()
        yield

    app = FastAPI(
        title="RiskLens Data Intelligence API",
        version="0.2.0",
        description=(
            "Credit risk & fraud scoring, RBAC policy retrieval, and guarded RAG question "
            "answering with citation verification."
        ),
        lifespan=lifespan,
    )
    # Accessor for operational tooling and tests (e.g. swapping the LLM provider).
    app.state.get_serving_state = _get_state

    # ------------------------------------------------------------ middleware
    @app.middleware("http")
    async def correlation_and_metrics(request: Request, call_next):  # type: ignore[no-untyped-def]
        incoming = request.headers.get("X-Request-ID", "")
        req_id = incoming if _REQUEST_ID_RE.match(incoming) else f"req_{uuid.uuid4().hex[:12]}"
        request.state.request_id = req_id
        token = correlation_id_var.set(req_id)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")
            m.HTTP_REQUESTS.labels(request.method, endpoint, str(status)).inc()
            m.HTTP_LATENCY.labels(request.method, endpoint).observe(time.perf_counter() - t0)
            correlation_id_var.reset(token)

    # -------------------------------------------------------- error handling
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {
            401: "unauthorized",
            403: "forbidden",
            404: "not_found",
            409: "conflict",
            503: "service_unavailable",
        }.get(exc.status_code, "http_error")
        return _error(
            exc.status_code, code, str(exc.detail), getattr(request.state, "request_id", None)
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Field locations and messages only; submitted values are not echoed back.
        details = [
            {"loc": [str(x) for x in e.get("loc", [])], "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        rid = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed.",
                    "request_id": rid,
                    "details": details,
                }
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        rid = getattr(request.state, "request_id", None)
        logger.error(
            "Unhandled API error", extra={"extra_fields": {"error_type": type(exc).__name__}}
        )
        return _error(500, "internal_error", "An internal error occurred.", rid)

    # ------------------------------------------------------- auth dependency
    def get_principal(x_api_key: str | None = Header(default=None)) -> Principal:
        try:
            return _get_state().authenticator.authenticate(x_api_key)
        except AuthError as exc:
            m.RBAC_DENIALS.labels(reason=exc.code).inc()
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    def authorize_or_deny(
        state: ServingState,
        principal: Principal,
        role: str | None,
        user_id: str | None,
        request_id: str,
        endpoint: str,
        endpoint_roles: frozenset[str] | None = None,
    ) -> str:
        try:
            effective = state.authenticator.authorize(principal, role, user_id)
            if endpoint_roles is not None and effective not in endpoint_roles:
                raise AuthError(403, "role_not_permitted_for_endpoint", "Role not permitted.")
            return effective
        except AuthError as exc:
            m.RBAC_DENIALS.labels(reason=exc.code).inc()
            event = SecurityEvent(
                event_type="authorization_denied",
                severity="warning",
                stage="auth",
                role=role if role and len(role) <= 64 else None,
                user_id_masked=mask_identifier(user_id or principal.user_id or "anonymous"),
                request_id=request_id,
                details={"reason": exc.code, "endpoint": endpoint},
            )
            m.GUARDRAIL_TRIGGERS.labels(guardrail="rbac", stage="auth").inc()
            log_security_event(event)
            state.persist_security_event(event)
            record_audit_event(
                engine=state.engine,
                request_id=request_id,
                endpoint=endpoint,
                caller_role=str(role or "missing")[:64],
                query_summary=f"denied:{exc.code}",
                returned_doc_ids=[],
                latency_ms=0.0,
                status_code=exc.status_code,
            )
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    # ---------------------------------------------------------------- health
    @app.get("/health", response_model=HealthResponseV2)
    def health() -> HealthResponseV2:
        state = _get_state()
        db_ok = False
        try:
            with state.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        loaded = {
            k: f"{v['model_name']} (feat_v={v['feature_version']})" for k, v in state.models.items()
        }
        llm_ok = bool(state.llm_chain and state.llm_chain.health())
        fallback = (
            state.llm_chain.fallback.name if state.llm_chain and state.llm_chain.fallback else None
        )
        deps: dict[str, dict[str, object]] = {
            "database": {"status": "ok" if db_ok else "down", "critical": True},
            "policy_index": {
                "status": "ok" if state.retriever is not None else "down",
                "critical": True,
                "chunks": state.chunk_count,
                "dense_backend": state.retriever.dense_backend if state.retriever else None,
            },
            "llm": {
                "status": "ok" if llm_ok else ("fallback" if fallback else "down"),
                "critical": False,
                "provider": state.llm_chain.describe() if state.llm_chain else None,
            },
            "scoring_models": {
                "status": "ok" if {"default", "fraud"} <= set(state.models) else "not_loaded",
                "critical": False,
            },
        }
        critical_ok = db_ok and state.retriever is not None
        return HealthResponseV2(
            status="ok" if critical_ok else "degraded",
            database_connected=db_ok,
            models_loaded=loaded,
            policy_chunks_indexed=state.chunk_count,
            dependencies=deps,
            auth_mode=state.authenticator.mode,
            policy_source=state.policy_source,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/score", response_model=ScoreResponse)
    def score(
        request: Request,
        payload: ScoreItemInput | BatchScoreRequest,
        x_caller_role: str = Header(default="underwriter"),
    ) -> ScoreResponse:
        state = _get_state()
        t0 = time.perf_counter()
        req_id = request.state.request_id
        items = payload.items if isinstance(payload, BatchScoreRequest) else [payload]

        if "default" not in state.models or "fraud" not in state.models:
            raise HTTPException(status_code=503, detail="Trained models are not loaded.")

        rows = [state.build_feature_row(it) for it in items]
        feat_frame = pd.DataFrame(rows)

        def_bundle = state.models["default"]
        frd_bundle = state.models["fraud"]

        def_probs = def_bundle["model"].predict_proba(feat_frame[def_bundle["feature_cols"]])[:, 1]
        frd_probs = frd_bundle["model"].predict_proba(feat_frame[frd_bundle["feature_cols"]])[:, 1]

        results: list[ScoreItemOutput] = []
        for idx, it in enumerate(items):
            dp = float(np.clip(def_probs[idx], 0.0, 1.0))
            fp = float(np.clip(frd_probs[idx], 0.0, 1.0))
            is_ring = int(rows[idx]["graph_is_ring_member"])
            decision: Literal["approve", "manual_review", "decline"]
            if fp >= 0.50 or dp >= 0.65:
                decision = "decline"
            elif fp >= 0.20 or dp >= 0.35 or is_ring == 1:
                decision = "manual_review"
            else:
                decision = "approve"

            results.append(
                ScoreItemOutput(
                    application_id=it.application_id,
                    customer_id_masked=mask_identifier(it.customer_id),
                    default_probability=round(dp, 5),
                    fraud_probability=round(fp, 5),
                    decision=decision,
                    graph_is_ring_member=is_ring,
                    feature_source="precomputed+on_the_fly",
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        record_audit_event(
            engine=state.engine,
            request_id=req_id,
            endpoint="/score",
            caller_role=x_caller_role,
            query_summary=f"batch_size={len(items)}; first_app={items[0].application_id}",
            returned_doc_ids=[r.application_id for r in results],
            latency_ms=latency_ms,
            status_code=200,
        )
        return ScoreResponse(
            request_id=req_id,
            count=len(results),
            latency_ms=round(latency_ms, 3),
            results=results,
        )

    @app.post("/retrieve", response_model=RetrieveResponseV2)
    def retrieve(
        request: Request,
        req: RetrieveRequest,
        principal: Principal = Depends(get_principal),
    ) -> RetrieveResponseV2:
        state = _get_state()
        t0 = time.perf_counter()
        req_id = request.state.request_id
        if state.retriever is None:
            raise HTTPException(status_code=503, detail="Policy retriever index is not loaded.")
        role = authorize_or_deny(state, principal, req.role, None, req_id, "/retrieve")

        masked_query = state.masker.mask(req.query).text
        t_r = time.perf_counter()
        hits = state.retriever.retrieve(
            query=masked_query,
            role=role,
            top_k=req.top_k,
            mode=req.mode,
            product=req.product,
            department=req.department,
        )
        m.RETRIEVAL_LATENCY.labels(mode=req.mode).observe(time.perf_counter() - t_r)
        if not hits:
            m.EMPTY_RETRIEVALS.inc()
        authz = state.retriever.authz_filter_report(masked_query, role, req.top_k, req.mode)
        if authz.filtered_out_count:
            # The caller's query matched restricted documents that RBAC withheld: audit it.
            m.RBAC_DENIALS.labels(reason="restricted_candidates_filtered").inc()
            state.persist_security_event(
                SecurityEvent(
                    event_type="rbac_filtered_restricted_candidates",
                    severity="info",
                    stage="retrieval",
                    role=role,
                    request_id=req_id,
                    details={
                        "filtered_out_count": authz.filtered_out_count,
                        "filtered_access_levels": authz.filtered_access_levels,
                    },
                )
            )
        gen = generate_grounded_answer(
            query=masked_query,
            retrieved=hits,
            role=role,
            template_version=req.prompt_version,
            use_ollama=req.use_ollama,
        )
        serialized = state.retriever.to_dicts(hits)
        chunks_out = [
            RetrieveChunkOut(
                rank=d["rank"],
                score=d["score"],
                chunk_id=d["chunk_id"],
                doc_id=d["doc_id"],
                title=d["title"],
                product=d["product"],
                department=d["department"],
                access_level=d["access_level"],
                version=d["version"],
                section=d["section"],
                text=d["text"],
            )
            for d in serialized
        ]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        returned_ids = [c.chunk_id for c in chunks_out]
        record_audit_event(
            engine=state.engine,
            request_id=req_id,
            endpoint="/retrieve",
            caller_role=role,
            query_summary=safe_log_summary(req.query, state.masker),
            returned_doc_ids=returned_ids,
            latency_ms=latency_ms,
            status_code=200,
        )
        return RetrieveResponseV2(
            request_id=req_id,
            role=role,
            mode=req.mode,
            latency_ms=round(latency_ms, 3),
            answer=gen["answer"],
            citations=gen["citations"],
            prompt_version=gen["prompt_version"],
            generation_backend=gen["generation_backend"],
            chunks=chunks_out,
            ranking={
                "mode": req.mode,
                "fusion": "reciprocal_rank_fusion(k=60)" if req.mode == "hybrid" else None,
                "score_semantics": {
                    "bm25": "BM25 score",
                    "dense": "cosine similarity",
                    "hybrid": "RRF score",
                }[req.mode],
                "cache_hit": state.retriever.last_cache_hit,
            },
            authorization=AuthorizationFilterOut(
                role=authz.role,
                allowed_access_levels=authz.allowed_levels,
                unfiltered_top_k=authz.unfiltered_top_k_count,
                filtered_out_count=authz.filtered_out_count,
                filtered_access_levels=authz.filtered_access_levels,
            ),
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(
        request: Request,
        req: AskRequest,
        principal: Principal = Depends(get_principal),
    ) -> AskResponse:
        state = _get_state()
        req_id = request.state.request_id
        if state.pipeline is None:
            raise HTTPException(status_code=503, detail="RAG pipeline is not available.")
        role = authorize_or_deny(state, principal, req.role, req.user_id, req_id, "/ask")
        result = state.pipeline.answer(
            question=req.question,
            role=role,
            user_id=req.user_id,
            request_id=req_id,
            conversation_id=req.conversation_id,
            mode=req.mode,
            top_k=req.top_k,
        )
        latency = float(result.metadata.get("total_latency_ms", 0.0))
        masked_q = safe_log_summary(req.question, state.masker, max_chars=400)
        try:
            record_ask(
                state.engine,
                {
                    "request_id": req_id,
                    "correlation_id": req_id,
                    "user_id_masked": mask_identifier(req.user_id),
                    "caller_role": role,
                    "conversation_id": req.conversation_id,
                    "query_fingerprint": fingerprint(req.question),
                    "query_masked": masked_q,
                    "status": result.status,
                    "abstain_reason": result.abstain_reason,
                    "cited_chunk_ids": json.dumps([c["chunk_id"] for c in result.citations]),
                    "llm_provider": result.metadata.get("llm_provider"),
                    "fallback_used": int(bool(result.metadata.get("fallback_used"))),
                    "guardrails": json.dumps(result.guardrails),
                    "latency_ms": latency,
                },
            )
            record_audit_event(
                engine=state.engine,
                request_id=req_id,
                endpoint="/ask",
                caller_role=role,
                query_summary=masked_q,
                returned_doc_ids=[c["chunk_id"] for c in result.citations],
                latency_ms=latency,
                status_code=200,
            )
        except Exception:  # noqa: BLE001
            logger.error("Failed to persist /ask audit record")
        if result.status == "error":
            raise HTTPException(
                status_code=503,
                detail="Answer generation is temporarily unavailable. Please retry later.",
            )
        ev = result.evidence
        confidence: Literal["high", "medium", "low", "none"] = "none"
        if result.status == "answered":
            confidence = "high" if ev.get("confidence") == "high" else "medium"
        return AskResponse(
            request_id=req_id,
            status=result.status,
            answer=result.answer,
            abstain_reason=result.abstain_reason,
            claims=[
                ClaimOut(
                    statement=v.statement,
                    citations=list(dict.fromkeys(v.valid_citations)),
                    supported=v.supported,
                    support_score=v.support_score,
                )
                for v in result.claims
            ],
            citations=[
                CitationOut(**{k: c[k] for k in CitationOut.model_fields}) for c in result.citations
            ],
            retrieved=[
                RetrievedRefOut(**{k: r[k] for k in RetrievedRefOut.model_fields})
                for r in result.retrieved
            ],
            evidence=EvidenceOut(
                confidence=confidence,
                query_coverage=ev.get("query_coverage"),
                groundedness=ev.get("groundedness"),
                claims_total=ev.get("claims_total", 0),
                claims_supported=ev.get("claims_supported", 0),
                claims_removed=ev.get("claims_removed", 0),
                invalid_citations=ev.get("invalid_citations", 0),
                conflicts=[
                    ConflictOut(
                        topic=c.topic,
                        current_doc_id=c.current_doc_id,
                        current_version=c.current_version,
                        superseded=c.superseded,
                    )
                    for c in result.conflicts
                ],
            ),
            guardrails=sorted(set(result.guardrails)),
            metadata=result.metadata,
        )

    # -------------------------------------------------------------- evaluate
    def _run_eval_job(state: ServingState, job_id: str, with_ollama: bool) -> None:
        from risklens.rag.full_eval import run_full_evaluation

        job = state.eval_jobs[job_id]
        job["status"] = "running"
        try:
            report = run_full_evaluation(
                processed_dir=state.proc_dir, artifact_dir=state.art_dir, with_ollama=with_ollama
            )
            job.update(
                status="succeeded",
                gate_passed=report["gate_passed"],
                summary=_eval_summary(report),
            )
        except Exception as exc:  # noqa: BLE001
            job.update(status="failed", message=type(exc).__name__)
        finally:
            job["finished_at"] = datetime.now(UTC).isoformat()
            try:
                record_eval_run(
                    state.engine,
                    {
                        "job_id": job_id,
                        "status": job["status"],
                        "gate_passed": int(bool(job.get("gate_passed"))),
                        "config_fingerprint": (job.get("summary") or {}).get("config_fingerprint"),
                        "summary": json.dumps(job.get("summary"), default=str),
                        "started_at": job["started_at"],
                        "finished_at": job["finished_at"],
                    },
                )
            except Exception:  # noqa: BLE001
                logger.error("Failed to persist evaluation run")

    @app.post("/evaluate", response_model=EvaluateResponse)
    def evaluate(
        request: Request,
        req: EvaluateRequest,
        principal: Principal = Depends(get_principal),
    ) -> EvaluateResponse | JSONResponse:
        state = _get_state()
        req_id = request.state.request_id
        authorize_or_deny(state, principal, req.role, None, req_id, "/evaluate", EVAL_ROLES)
        if req.action == "latest":
            path = state.art_dir / "rag" / "full_eval" / "report.json"
            if not path.exists():
                return EvaluateResponse(status="not_found", message="No evaluation has run yet.")
            report = json.loads(path.read_text(encoding="utf-8"))
            return EvaluateResponse(
                status="available", gate_passed=report["gate_passed"], summary=_eval_summary(report)
            )
        if req.action == "status":
            job = state.eval_jobs.get(req.job_id or "")
            if job is None:
                return EvaluateResponse(job_id=req.job_id, status="not_found")
            return EvaluateResponse(
                job_id=req.job_id,
                status=job["status"],
                gate_passed=job.get("gate_passed"),
                summary=job.get("summary"),
                message=job.get("message"),
            )
        # action == "run": asynchronous; never blocks the request on the full benchmark.
        with state.eval_lock:
            if any(j["status"] in ("queued", "running") for j in state.eval_jobs.values()):
                raise HTTPException(status_code=409, detail="An evaluation is already running.")
            job_id = f"eval_{uuid.uuid4().hex[:10]}"
            state.eval_jobs[job_id] = {
                "status": "queued",
                "started_at": datetime.now(UTC).isoformat(),
            }
        state.eval_executor.submit(_run_eval_job, state, job_id, req.with_ollama)
        return JSONResponse(
            status_code=202,
            content=EvaluateResponse(job_id=job_id, status="queued").model_dump(),
            headers={"X-Request-ID": req_id},
        )

    return app


def _eval_summary(report: dict[str, Any]) -> dict[str, Any]:
    answer = {k: v for k, v in report.get("answer", {}).items() if k != "by_category"}
    return {
        "generated_at": report.get("generated_at"),
        "config_fingerprint": report.get("config_fingerprint"),
        "dense_backend": report.get("dense_backend"),
        "retrieval": report.get("retrieval"),
        "answer": answer,
        "stress": {k: v for k, v in report.get("stress", {}).items() if k != "by_fault_type"},
        "failed_checks": [c["name"] for c in report.get("gate_checks", []) if not c["passed"]],
    }


app = create_app(lazy=True)
