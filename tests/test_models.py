"""Tests for time-based splitting, credit/fraud metrics, MLflow tracking, and error analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risklens.features.pandas_features import compute_features_pandas
from risklens.models.metrics import evaluate_predictions
from risklens.models.split import time_based_split
from risklens.models.train import train_all_models
from risklens.validation.quarantine import run_validation_pipeline


def test_time_based_split_is_strictly_ordered(small_dataset_dir: Path, tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=tmp_path / "art",
        database_url=f"sqlite:///{(tmp_path / 'split.db').as_posix()}",
    )
    apps = pd.read_parquet(proc_dir / "loan_applications.parquet")
    split = time_based_split(apps)
    assert split.train["application_timestamp"].max() <= split.val["application_timestamp"].min()
    assert split.val["application_timestamp"].max() <= split.test["application_timestamp"].min()


def test_metrics_computation() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.75, 0.85, 0.95])
    m = evaluate_predictions(y_true, y_prob, review_budget_frac=0.2)
    assert m["roc_auc"] == 1.0
    assert m["ks_statistic"] == 1.0
    assert m["precision_at_budget"] == 1.0
    assert 0.0 <= m["ece"] <= 1.0


def test_train_all_models_with_mlflow(small_dataset_dir: Path, tmp_path: Path) -> None:
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=f"sqlite:///{(tmp_path / 'train.db').as_posix()}",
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

    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow_test.db').as_posix()}"
    res = train_all_models(
        features_path=feat_path,
        artifact_dir=art_dir,
        tracking_uri=mlflow_uri,
        include_graph_features=False,
    )

    assert "default" in res and "fraud" in res
    assert res["default"]["test_metrics"]["roc_auc"] > 0.60
    assert Path(res["default"]["bundle_path"]).exists()
    assert (art_dir / "models" / "error_analysis_default_lgbm.md").exists()
    assert (art_dir / "models" / "error_analysis_fraud_lgbm_baseline.md").exists()
    assert res["default"]["registry_stage"] in {"Staging", "Production"}
