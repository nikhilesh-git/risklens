"""Pandas point-in-time feature pipeline (reference & online serving consistency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risklens.config import get_settings

SEVERITY_MAP = {
    "none": 0,
    "early_reminder": 1,
    "dpd_30": 2,
    "dpd_60": 3,
    "hardship": 4,
}


def compute_features_pandas(
    customers_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    bureau_df: pd.DataFrame,
    crm_df: pd.DataFrame,
    applications_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute the exact 23 point-in-time features in vectorized pandas."""
    apps = applications_df[
        [
            "application_id",
            "customer_id",
            "application_timestamp",
            "loan_amount",
            "loan_term_months",
            "ip_region",
            "default_label",
            "fraud_label",
        ]
    ].copy()
    apps["_app_ts"] = pd.to_datetime(apps["application_timestamp"], utc=True)

    cust = customers_df[["customer_id", "income_annual", "region"]].copy()
    base = apps.merge(cust, on="customer_id", how="inner")
    base["loan_to_income_ratio"] = base["loan_amount"] / np.maximum(base["income_annual"], 1.0)
    base["ip_region_mismatch"] = (base["ip_region"] != base["region"]).astype(int)

    # 1. Credit bureau point-in-time as-of join + LAG delinquency trend
    bur = bureau_df.copy()
    bur["_snap_ts"] = pd.to_datetime(bur["snapshot_date"], utc=True)
    bur = bur.sort_values(["customer_id", "_snap_ts", "snapshot_id"]).reset_index(drop=True)
    bur["delinquency_trend_30d"] = (
        bur.groupby("customer_id")["delinquency_30d_count"].diff().fillna(0.0)
    )

    # merge_asof requires global monotonic sort on the join key
    apps_sorted = base[["application_id", "customer_id", "_app_ts"]].sort_values("_app_ts")
    bur_sorted = bur.sort_values("_snap_ts")
    asof_bur = pd.merge_asof(
        apps_sorted,
        bur_sorted[
            [
                "customer_id",
                "_snap_ts",
                "credit_score",
                "credit_utilization",
                "delinquency_30d_count",
                "delinquency_90d_count",
                "inquiries_6m",
                "total_debt",
                "delinquency_trend_30d",
            ]
        ],
        left_on="_app_ts",
        right_on="_snap_ts",
        by="customer_id",
        direction="backward",
        allow_exact_matches=True,
    )

    # 2. Transactions strictly before application_timestamp
    tx = transactions_df[
        [
            "customer_id",
            "tx_timestamp",
            "amount",
            "merchant_category",
            "device_id",
            "is_international",
        ]
    ].copy()
    tx["_tx_ts"] = pd.to_datetime(tx["tx_timestamp"], utc=True)
    tx_joined = base[["application_id", "customer_id", "_app_ts"]].merge(
        tx, on="customer_id", how="inner"
    )
    tx_joined = tx_joined[tx_joined["_tx_ts"] < tx_joined["_app_ts"]].copy()

    if len(tx_joined) > 0:
        tx_joined["_days_ago"] = (
            (tx_joined["_app_ts"] - tx_joined["_tx_ts"]).dt.total_seconds() / 86400.0
        )
        tx_joined["_in_30d"] = (tx_joined["_days_ago"] <= 30.0).astype(int)
        tx_joined["_in_90d"] = (tx_joined["_days_ago"] <= 90.0).astype(int)
        tx_joined["_amt_30d"] = np.where(tx_joined["_in_30d"] == 1, tx_joined["amount"], 0.0)
        tx_joined["_amt_90d"] = np.where(tx_joined["_in_90d"] == 1, tx_joined["amount"], 0.0)
        tx_joined["_hr_amt_90d"] = np.where(
            (tx_joined["_in_90d"] == 1)
            & (tx_joined["merchant_category"].isin(["gambling", "crypto_exchange"])),
            tx_joined["amount"],
            0.0,
        )
        tx_joined["_intl_90d"] = np.where(
            (tx_joined["_in_90d"] == 1) & (tx_joined["is_international"] == 1),
            1,
            0,
        )
        tx_joined["_dev_90d"] = np.where(
            tx_joined["_in_90d"] == 1, tx_joined["device_id"], None
        )

        tx_agg = (
            tx_joined.groupby("application_id", as_index=False)
            .agg(
                tx_count_30d=("_in_30d", "sum"),
                tx_spend_30d=("_amt_30d", "sum"),
                tx_count_90d=("_in_90d", "sum"),
                tx_spend_90d=("_amt_90d", "sum"),
                _hr_spend_90d=("_hr_amt_90d", "sum"),
                _intl_count_90d=("_intl_90d", "sum"),
                tx_distinct_devices_90d=("_dev_90d", "nunique"),
                days_since_last_tx=("_days_ago", "min"),
            )
        )
    else:
        tx_agg = pd.DataFrame(
            columns=[
                "application_id",
                "tx_count_30d",
                "tx_spend_30d",
                "tx_count_90d",
                "tx_spend_90d",
                "_hr_spend_90d",
                "_intl_count_90d",
                "tx_distinct_devices_90d",
                "days_since_last_tx",
            ]
        )

    # 3. CRM collections in [app_ts - 90d, app_ts)
    crm = crm_df[["customer_id", "event_timestamp", "collections_stage"]].copy()
    crm["_crm_ts"] = pd.to_datetime(crm["event_timestamp"], utc=True)
    crm["_sev"] = crm["collections_stage"].map(SEVERITY_MAP).fillna(0).astype(int)
    crm_joined = base[["application_id", "customer_id", "_app_ts"]].merge(
        crm, on="customer_id", how="inner"
    )
    crm_days = (crm_joined["_app_ts"] - crm_joined["_crm_ts"]).dt.total_seconds() / 86400.0
    crm_joined = crm_joined[(crm_days > 0.0) & (crm_days <= 90.0)]

    if len(crm_joined) > 0:
        crm_agg = crm_joined.groupby("application_id", as_index=False).agg(
            crm_contact_count_90d=("_sev", "count"),
            crm_max_severity_90d=("_sev", "max"),
        )
    else:
        crm_agg = pd.DataFrame(
            columns=["application_id", "crm_contact_count_90d", "crm_max_severity_90d"]
        )

    # Combine all blocks cleanly
    out = (
        base.merge(asof_bur.drop(columns=["customer_id", "_app_ts", "_snap_ts"]), on="application_id", how="left")
        .merge(tx_agg, on="application_id", how="left")
        .merge(crm_agg, on="application_id", how="left")
    )

    out["tx_count_30d"] = out["tx_count_30d"].fillna(0).astype(int)
    out["tx_spend_30d"] = out["tx_spend_30d"].fillna(0.0).astype(float)
    out["tx_count_90d"] = out["tx_count_90d"].fillna(0).astype(int)
    out["tx_spend_90d"] = out["tx_spend_90d"].fillna(0.0).astype(float)
    out["_hr_spend_90d"] = out["_hr_spend_90d"].fillna(0.0).astype(float)
    out["_intl_count_90d"] = out["_intl_count_90d"].fillna(0).astype(int)
    out["tx_distinct_devices_90d"] = out["tx_distinct_devices_90d"].fillna(0).astype(int)
    out["days_since_last_tx"] = out["days_since_last_tx"].fillna(999.0).astype(float)

    out["tx_velocity_ratio_30d_90d"] = np.where(
        out["tx_count_90d"] == 0,
        0.0,
        out["tx_count_30d"] / (out["tx_count_90d"] / 3.0),
    )
    out["tx_high_risk_mcc_ratio_90d"] = np.where(
        out["tx_spend_90d"] <= 0.0,
        0.0,
        out["_hr_spend_90d"] / out["tx_spend_90d"],
    )
    out["tx_intl_ratio_90d"] = np.where(
        out["tx_count_90d"] == 0,
        0.0,
        out["_intl_count_90d"] / np.maximum(out["tx_count_90d"], 1),
    )

    out["credit_score"] = out["credit_score"].fillna(650.0).astype(float)
    out["credit_utilization"] = out["credit_utilization"].fillna(0.35).astype(float)
    out["delinquency_30d_count"] = out["delinquency_30d_count"].fillna(0.0).astype(float)
    out["delinquency_90d_count"] = out["delinquency_90d_count"].fillna(0.0).astype(float)
    out["inquiries_6m"] = out["inquiries_6m"].fillna(0.0).astype(float)
    out["total_debt"] = out["total_debt"].fillna(0.0).astype(float)
    out["debt_to_income_ratio"] = out["total_debt"] / np.maximum(out["income_annual"], 1.0)
    out["delinquency_trend_30d"] = out["delinquency_trend_30d"].fillna(0.0).astype(float)

    out["crm_contact_count_90d"] = out["crm_contact_count_90d"].fillna(0).astype(int)
    out["crm_max_severity_90d"] = out["crm_max_severity_90d"].fillna(0).astype(int)

    cols = [
        "application_id",
        "customer_id",
        "application_timestamp",
        "default_label",
        "fraud_label",
        "income_annual",
        "loan_amount",
        "loan_term_months",
        "loan_to_income_ratio",
        "ip_region_mismatch",
        "tx_count_30d",
        "tx_spend_30d",
        "tx_count_90d",
        "tx_spend_90d",
        "tx_velocity_ratio_30d_90d",
        "tx_high_risk_mcc_ratio_90d",
        "tx_intl_ratio_90d",
        "tx_distinct_devices_90d",
        "days_since_last_tx",
        "credit_score",
        "credit_utilization",
        "delinquency_30d_count",
        "delinquency_90d_count",
        "inquiries_6m",
        "debt_to_income_ratio",
        "delinquency_trend_30d",
        "crm_contact_count_90d",
        "crm_max_severity_90d",
    ]
    return out[cols].sort_values(["application_timestamp", "application_id"]).reset_index(drop=True)


def compute_features_from_processed(processed_dir: Path | None = None) -> pd.DataFrame:
    """Load validated Parquet tables and compute features via pandas."""
    settings = get_settings()
    src = processed_dir or settings.resolved_processed_dir
    return compute_features_pandas(
        customers_df=pd.read_parquet(src / "customers.parquet"),
        transactions_df=pd.read_parquet(src / "transactions.parquet"),
        bureau_df=pd.read_parquet(src / "credit_bureau_snapshots.parquet"),
        crm_df=pd.read_parquet(src / "crm_collections.parquet"),
        applications_df=pd.read_parquet(src / "loan_applications.parquet"),
    )
