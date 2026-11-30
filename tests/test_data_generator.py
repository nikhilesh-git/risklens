"""Tests for synthetic data generation, privacy hashing, and SQL loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from data.load_postgres import load_all_tables
from risklens.db import get_engine
from risklens.privacy import hash_identifier, mask_identifier


def test_privacy_helpers() -> None:
    h1 = hash_identifier("123-45-6789", salt="test-salt")
    h2 = hash_identifier("123-45-6789", salt="test-salt")
    h3 = hash_identifier("999-99-9999", salt="test-salt")
    assert h1 == h2
    assert h1 != h3
    assert len(h1) == 16
    assert mask_identifier("cust_abcdef123456") == "cust***********56"


def test_synthetic_generation_outputs_and_rates(small_dataset_dir: Path) -> None:
    customers = pd.read_parquet(small_dataset_dir / "customers.parquet")
    transactions = pd.read_parquet(small_dataset_dir / "transactions.parquet")
    bureau = pd.read_parquet(small_dataset_dir / "credit_bureau_snapshots.parquet")
    crm = pd.read_parquet(small_dataset_dir / "crm_collections.parquet")
    apps = pd.read_parquet(small_dataset_dir / "loan_applications.parquet")
    policies = pd.read_parquet(small_dataset_dir / "policy_documents.parquet")

    assert len(customers) >= 1000
    assert len(transactions) >= 6000
    assert len(bureau) >= 1500
    assert len(crm) >= 350
    assert len(apps) >= 650
    assert len(policies) == 60

    # Check realistic default (~5-10% on 1000-cust sample) and fraud (~0.5-3.5%) rates
    default_rate = apps["default_label"].mean()
    fraud_rate = apps["fraud_label"].mean()
    assert 0.03 <= default_rate <= 0.14
    assert 0.005 <= fraud_rate <= 0.05

    # Planted leakage trap exists
    assert "post_app_recovery_score" in apps.columns

    # Planted fraud rings produce shared devices
    device_counts = customers["primary_device_hash"].value_counts()
    assert (device_counts >= 3).sum() >= 2

    # Injected data quality faults exist for validation to catch
    assert (transactions["amount"] < 0).any()
    assert customers["income_annual"].isna().any()
    assert (bureau["credit_score"] > 850).any()

    # Policy access levels include restricted fraud-investigation-only docs
    assert "fraud_investigation_only" in set(policies["access_level"])
    assert "collections_agent" in set(policies["access_level"])


def test_load_tables_into_sqlite(small_dataset_dir: Path, tmp_path: Path) -> None:
    db_path = tmp_path / "test_risklens.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    counts = load_all_tables(data_dir=small_dataset_dir, database_url=db_url)
    assert counts["policy_documents"] == 60
    assert counts["customers"] >= 1000

    engine = get_engine(db_url)
    with engine.connect() as conn:
        n_apps = conn.execute(text("SELECT COUNT(*) FROM loan_applications")).scalar_one()
    assert n_apps == counts["loan_applications"]
