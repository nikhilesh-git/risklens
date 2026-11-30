"""FastAPI serving application for real-time scoring and RBAC policy retrieval."""

from __future__ import annotations

import pickle
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from sqlalchemy import text

from risklens.api.audit import record_audit_event
from risklens.api.schemas import (
    BatchScoreRequest,
    HealthResponse,
    RetrieveChunkOut,
    RetrieveRequest,
    RetrieveResponse,
    ScoreItemInput,
    ScoreItemOutput,
    ScoreResponse,
)
from risklens.config import get_settings
from risklens.db import ensure_schema, get_engine
from risklens.privacy import mask_identifier
from risklens.rag.chunker import build_chunks
from risklens.rag.prompts import generate_grounded_answer
from risklens.rag.retriever import HybridPolicyRetriever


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
        self._load_policy_retriever()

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
            chunks = build_chunks(policies_df, strategy="section_aware")
            self.retriever = HybridPolicyRetriever(
                chunks, prefer_pretrained=True, local_files_only=True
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


def create_app(
    database_url: str | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    lazy: bool = False,
) -> FastAPI:
    """Construct and configure the RiskLens FastAPI application."""
    state_holder: dict[str, ServingState] = {}

    def _get_state() -> ServingState:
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
        version="0.1.0",
        description="Credit risk, fraud-ring scoring, and RBAC policy RAG serving API.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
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
        return HealthResponse(
            status="ok" if db_ok else "degraded",
            database_connected=db_ok,
            models_loaded=loaded,
            policy_chunks_indexed=state.chunk_count,
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(
        payload: ScoreItemInput | BatchScoreRequest,
        x_caller_role: str = Header(default="underwriter"),
    ) -> ScoreResponse:
        state = _get_state()
        t0 = time.perf_counter()
        req_id = f"req_{uuid.uuid4().hex[:12]}"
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

    @app.post("/retrieve", response_model=RetrieveResponse)
    def retrieve(req: RetrieveRequest) -> RetrieveResponse:
        state = _get_state()
        t0 = time.perf_counter()
        req_id = f"req_{uuid.uuid4().hex[:12]}"
        if state.retriever is None:
            raise HTTPException(status_code=503, detail="Policy retriever index is not loaded.")

        hits = state.retriever.retrieve(
            query=req.query,
            role=req.role,
            top_k=req.top_k,
            mode=req.mode,
            product=req.product,
            department=req.department,
        )
        gen = generate_grounded_answer(
            query=req.query,
            retrieved=hits,
            role=req.role,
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
            caller_role=req.role,
            query_summary=req.query,
            returned_doc_ids=returned_ids,
            latency_ms=latency_ms,
            status_code=200,
        )
        return RetrieveResponse(
            request_id=req_id,
            role=req.role,
            mode=req.mode,
            latency_ms=round(latency_ms, 3),
            answer=gen["answer"],
            citations=gen["citations"],
            prompt_version=gen["prompt_version"],
            generation_backend=gen["generation_backend"],
            chunks=chunks_out,
        )

    return app


app = create_app(lazy=True)
