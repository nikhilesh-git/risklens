"""Tests for PSI/KS drift checks, anomaly detection, and simulated drift alert reports."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risklens.features.pandas_features import compute_features_pandas
from risklens.models.train import train_all_models
from risklens.monitoring.drift import (
    check_data_anomalies,
    compute_ks,
    compute_psi,
    run_monitoring_pipeline,
)
from risklens.validation.quarantine import run_validation_pipeline


def test_psi_ks_and_anomaly_checks() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(700, 40, size=1000)
    same = rng.normal(700, 40, size=1000)
    shifted = rng.normal(610, 45, size=1000)

    assert compute_psi(ref, same) < 0.08
    assert compute_psi(ref, shifted) > 0.25

    ks_same, _ = compute_ks(ref, same)
    ks_shift, p_shift = compute_ks(ref, shifted)
    assert ks_same < 0.10
    assert ks_shift > 0.30 and p_shift < 0.001

    bad_df = pd.DataFrame({"credit_score": [999.0, 700.0], "loan_amount": [-100.0, 5000.0]})
    anomalies = check_data_anomalies(bad_df, ["credit_score", "loan_amount"])
    assert len(anomalies) == 2


def test_monitoring_pipeline_triggers_alert_on_drifted_batch(
    small_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=f"sqlite:///{(tmp_path / 'mon.db').as_posix()}",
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

    train_all_models(
        features_path=feat_path,
        artifact_dir=art_dir,
        tracking_uri=f"sqlite:///{(tmp_path / 'mlflow_mon.db').as_posix()}",
        include_graph_features=False,
    )

    summary = run_monitoring_pipeline(features_path=feat_path, artifact_dir=art_dir)
    assert summary["drifted_batch_alert"] is True
    assert summary["drifted_alert_feature_count"] >= 3
    assert summary["drifted_score_drift"]["evaluated"] is True
    assert Path(summary["report_md"]).exists()
    assert Path(summary["report_html"]).exists()
