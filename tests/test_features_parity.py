"""Tests for feature registry docs, SQL/Pandas/PySpark parity, and point-in-time correctness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risklens.features.doc_generator import generate_feature_notes, get_registered_feature_names
from risklens.features.pandas_features import compute_features_pandas
from risklens.features.spark_features import compute_features_spark, is_spark_available
from risklens.features.sql_features import compute_features_sql
from risklens.validation.quarantine import run_validation_pipeline


@pytest.fixture(scope="module")
def validated_small_dir(tmp_path_factory: pytest.TempPathFactory, small_dataset_dir: Path) -> Path:
    proc_dir = tmp_path_factory.mktemp("validated_features")
    art_dir = tmp_path_factory.mktemp("val_art")
    db_url = f"sqlite:///{(tmp_path_factory.mktemp('val_db') / 'val.db').as_posix()}"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=db_url,
    )
    return proc_dir


def test_feature_registry_and_doc_generation(tmp_path: Path) -> None:
    names = get_registered_feature_names()
    assert len(names) == 23
    assert "post_app_recovery_score" not in names

    out_doc = tmp_path / "feature_notes.md"
    generate_feature_notes(output_path=out_doc)
    text = out_doc.read_text(encoding="utf-8")
    for feat in names:
        assert feat in text


def test_sql_vs_pandas_feature_parity(validated_small_dir: Path, tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'feat_parity.db').as_posix()}"
    sql_df = compute_features_sql(
        database_url=db_url,
        processed_dir=validated_small_dir,
        output_path=tmp_path / "sql_features.parquet",
    )
    pandas_df = compute_features_pandas(
        customers_df=pd.read_parquet(validated_small_dir / "customers.parquet"),
        transactions_df=pd.read_parquet(validated_small_dir / "transactions.parquet"),
        bureau_df=pd.read_parquet(validated_small_dir / "credit_bureau_snapshots.parquet"),
        crm_df=pd.read_parquet(validated_small_dir / "crm_collections.parquet"),
        applications_df=pd.read_parquet(validated_small_dir / "loan_applications.parquet"),
    )

    assert list(sql_df.columns) == list(pandas_df.columns)
    assert (sql_df["application_id"].values == pandas_df["application_id"].values).all()

    feature_names = get_registered_feature_names()
    for col in feature_names:
        np.testing.assert_allclose(
            sql_df[col].to_numpy(dtype=float),
            pandas_df[col].to_numpy(dtype=float),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"Parity mismatch on column {col}",
        )


def test_point_in_time_no_future_leakage(validated_small_dir: Path) -> None:
    customers = pd.read_parquet(validated_small_dir / "customers.parquet")
    transactions = pd.read_parquet(validated_small_dir / "transactions.parquet")
    bureau = pd.read_parquet(validated_small_dir / "credit_bureau_snapshots.parquet")
    crm = pd.read_parquet(validated_small_dir / "crm_collections.parquet")
    apps = pd.read_parquet(validated_small_dir / "loan_applications.parquet").head(20).copy()

    baseline = compute_features_pandas(customers, transactions, bureau, crm, apps)

    # Inject future transactions & future bureau snapshot AFTER application_timestamp
    target_row = apps.iloc[0]
    future_ts = (
        pd.to_datetime(target_row["application_timestamp"], utc=True) + pd.Timedelta(days=5)
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    future_tx = pd.DataFrame(
        [
            {
                "tx_id": "tx_future_leak_test",
                "customer_id": target_row["customer_id"],
                "tx_timestamp": future_ts,
                "amount": 99999.0,
                "merchant_id": "mrc_future",
                "merchant_category": "gambling",
                "channel": "web",
                "device_id": "dev_future_999",
                "geo_region": "NE",
                "is_international": 1,
            }
        ]
    )
    future_bur = pd.DataFrame(
        [
            {
                "snapshot_id": "bur_future_leak_test",
                "customer_id": target_row["customer_id"],
                "snapshot_date": future_ts[:10],
                "credit_score": 300.0,
                "num_open_tradelines": 20.0,
                "credit_utilization": 0.99,
                "delinquency_30d_count": 10.0,
                "delinquency_90d_count": 5.0,
                "inquiries_6m": 12.0,
                "total_debt": 500000.0,
            }
        ]
    )

    perturbed = compute_features_pandas(
        customers,
        pd.concat([transactions, future_tx], ignore_index=True),
        pd.concat([bureau, future_bur], ignore_index=True),
        crm,
        apps,
    )
    pd.testing.assert_frame_equal(baseline, perturbed)


@pytest.mark.skipif(
    not is_spark_available(), reason="Java runtime not installed on host for local PySpark"
)
def test_pyspark_vs_pandas_feature_parity(validated_small_dir: Path) -> None:
    spark_df = compute_features_spark(processed_dir=validated_small_dir)
    pandas_df = compute_features_pandas(
        customers_df=pd.read_parquet(validated_small_dir / "customers.parquet"),
        transactions_df=pd.read_parquet(validated_small_dir / "transactions.parquet"),
        bureau_df=pd.read_parquet(validated_small_dir / "credit_bureau_snapshots.parquet"),
        crm_df=pd.read_parquet(validated_small_dir / "crm_collections.parquet"),
        applications_df=pd.read_parquet(validated_small_dir / "loan_applications.parquet"),
    )
    for col in get_registered_feature_names():
        np.testing.assert_allclose(
            spark_df[col].to_numpy(dtype=float),
            pandas_df[col].to_numpy(dtype=float),
            rtol=1e-4,
            atol=1e-4,
            err_msg=f"Spark parity mismatch on column {col}",
        )
