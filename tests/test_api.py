"""Tests for FastAPI /health, /score (single & batch), /retrieve RBAC, and SQL audit logging."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import text

from risklens.api.app import create_app
from risklens.db import get_engine
from risklens.features.pandas_features import compute_features_pandas
from risklens.graph.fraud_rings import run_graph_pipeline
from risklens.models.train import train_all_models
from risklens.validation.quarantine import run_validation_pipeline


def test_fastapi_endpoints_rbac_and_audit_log(
    small_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"

    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=db_url,
    )
    features_df = compute_features_pandas(
        customers_df=pd.read_parquet(proc_dir / "customers.parquet"),
        transactions_df=pd.read_parquet(proc_dir / "transactions.parquet"),
        bureau_df=pd.read_parquet(proc_dir / "credit_bureau_snapshots.parquet"),
        crm_df=pd.read_parquet(proc_dir / "crm_collections.parquet"),
        applications_df=pd.read_parquet(proc_dir / "loan_applications.parquet"),
    )
    feat_path = proc_dir / "features.parquet"
    features_df.to_parquet(feat_path, index=False)
    enriched_path = proc_dir / "features_with_graph.parquet"
    run_graph_pipeline(
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        features_path=feat_path,
        output_features_path=enriched_path,
    )
    train_all_models(
        features_path=enriched_path,
        artifact_dir=art_dir,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow_api.db').as_posix()}",
        include_graph_features=True,
    )

    app = create_app(database_url=db_url, processed_dir=proc_dir, artifact_dir=art_dir)
    with TestClient(app) as client:
        # 1. /health
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_body = h_resp.json()
        assert h_body["status"] == "ok"
        assert h_body["database_connected"] is True
        assert "default" in h_body["models_loaded"]
        assert "fraud" in h_body["models_loaded"]
        assert h_body["policy_chunks_indexed"] > 0

        # 2. /score single & batch + validation check
        sample_custs = (
            pd.read_parquet(proc_dir / "customers.parquet")["customer_id"].head(2).tolist()
        )
        single_resp = client.post(
            "/score",
            json={
                "application_id": "app_live_001",
                "customer_id": sample_custs[0],
                "loan_amount": 12000.0,
                "loan_term_months": 36,
                "ip_region": "NE",
                "recent_tx_count_1h": 3,
                "recent_tx_amount_1h": 950.0,
            },
        )
        assert single_resp.status_code == 200
        assert single_resp.json()["count"] == 1
        assert single_resp.json()["results"][0]["decision"] in {
            "approve",
            "manual_review",
            "decline",
        }

        batch_resp = client.post(
            "/score",
            json={
                "items": [
                    {
                        "application_id": "app_b1",
                        "customer_id": sample_custs[0],
                        "loan_amount": 8000.0,
                    },
                    {
                        "application_id": "app_b2",
                        "customer_id": sample_custs[1],
                        "loan_amount": 25000.0,
                    },
                ]
            },
        )
        assert batch_resp.status_code == 200
        assert batch_resp.json()["count"] == 2

        invalid_resp = client.post(
            "/score",
            json={
                "application_id": "app_bad",
                "customer_id": sample_custs[0],
                "loan_amount": -500.0,
            },
        )
        assert invalid_resp.status_code == 422

        # 3. /retrieve with RBAC check
        coll_resp = client.post(
            "/retrieve",
            json={
                "query": "connected component fraud ring containment SOP hold code FRD",
                "role": "collections_agent",
                "top_k": 5,
                "mode": "hybrid",
            },
        )
        assert coll_resp.status_code == 200
        assert all(
            c["access_level"] != "fraud_investigation_only" for c in coll_resp.json()["chunks"]
        )

        fraud_resp = client.post(
            "/retrieve",
            json={
                "query": "connected component fraud ring containment SOP hold code FRD",
                "role": "fraud_investigator",
                "top_k": 5,
                "mode": "hybrid",
            },
        )
        assert fraud_resp.status_code == 200
        assert any(
            c["access_level"] == "fraud_investigation_only" for c in fraud_resp.json()["chunks"]
        )

    # 4. Audit log persistence check
    engine = get_engine(db_url)
    with engine.connect() as conn:
        audit_rows = conn.execute(
            text("SELECT endpoint, caller_role, returned_doc_ids FROM api_audit_log")
        ).fetchall()
    assert len(audit_rows) == 4
    endpoints = [r[0] for r in audit_rows]
    assert endpoints.count("/score") == 2
    assert endpoints.count("/retrieve") == 2
