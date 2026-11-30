"""Tests proving automated leakage checks catch the planted post-application leakage feature."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from risklens.features.doc_generator import get_registered_feature_names
from risklens.features.pandas_features import compute_features_pandas
from risklens.models.leakage import DataLeakageError, check_for_leakage
from risklens.validation.quarantine import run_validation_pipeline


def test_leakage_detector_catches_planted_post_app_feature(
    small_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=f"sqlite:///{(tmp_path / 'leak.db').as_posix()}",
    )

    apps = pd.read_parquet(proc_dir / "loan_applications.parquet")
    features = compute_features_pandas(
        customers_df=pd.read_parquet(proc_dir / "customers.parquet"),
        transactions_df=pd.read_parquet(proc_dir / "transactions.parquet"),
        bureau_df=pd.read_parquet(proc_dir / "credit_bureau_snapshots.parquet"),
        crm_df=pd.read_parquet(proc_dir / "crm_collections.parquet"),
        applications_df=apps,
    )
    registered = get_registered_feature_names()

    # 1. Clean registered features must pass
    clean_report = check_for_leakage(
        train_df=features,
        feature_cols=registered,
        target_col="default_label",
        allowed_features=registered,
        strict=True,
    )
    assert clean_report.passed

    # 2. Including the planted leaky feature fails strict leakage check
    leaky_df = features.merge(
        apps[["application_id", "post_app_recovery_score"]],
        on="application_id",
        how="inner",
    )
    with pytest.raises(DataLeakageError, match="post_app_recovery_score"):
        check_for_leakage(
            train_df=leaky_df,
            feature_cols=registered + ["post_app_recovery_score"],
            target_col="default_label",
            allowed_features=registered,
            strict=True,
        )

    # 3. Even if renamed and allowlist disabled, statistical AUC/corr screen catches it
    leaky_df["innocent_looking_score"] = leaky_df["post_app_recovery_score"]
    with pytest.raises(DataLeakageError, match="innocent_looking_score"):
        check_for_leakage(
            train_df=leaky_df,
            feature_cols=registered + ["innocent_looking_score"],
            target_col="default_label",
            allowed_features=None,
            strict=True,
        )
