"""Tests for NetworkX entity resolution, fraud ring detection, and fraud model lift."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from risklens.features.pandas_features import compute_features_pandas
from risklens.graph.fraud_rings import run_graph_pipeline
from risklens.models.train import train_all_models
from risklens.validation.quarantine import run_validation_pipeline


def test_graph_detects_fraud_rings_and_feeds_fraud_model(
    small_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=f"sqlite:///{(tmp_path / 'graph.db').as_posix()}",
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
    summary = run_graph_pipeline(
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        features_path=feat_path,
        output_features_path=enriched_path,
    )

    assert summary["detected_rings_count"] >= 2
    assert summary["ring_members_detected"] >= 6
    assert enriched_path.exists()

    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow_graph.db').as_posix()}"
    res = train_all_models(
        features_path=enriched_path,
        artifact_dir=art_dir,
        tracking_uri=mlflow_uri,
        include_graph_features=True,
    )
    assert res["fraud"]["model_name"] == "fraud_lgbm_with_graph"
    assert res["fraud"]["feature_count"] == 29
    assert res["fraud"]["test_metrics"]["roc_auc"] > 0.70
