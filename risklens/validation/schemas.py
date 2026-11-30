"""Pandera validation schemas for every RiskLens source table."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from data.generate_synthetic import (
    AGE_BANDS,
    APP_CHANNELS,
    CHANNELS,
    COLLECTIONS_STAGES,
    EMPLOYMENT_TYPES,
    KYC_TIERS,
    LOAN_PURPOSES,
    MERCHANT_CATEGORIES,
    REGIONS,
)


def _valid_date_series(series: pd.Series, min_year: int = 2020, max_year: int = 2026) -> pd.Series:
    """Vectorized check that date/timestamp strings parse cleanly and lie in [min_year, max_year]."""
    parsed = pd.to_datetime(series, errors="coerce", utc=True)
    return parsed.notna() & (parsed.dt.year >= min_year) & (parsed.dt.year <= max_year)


def _date_check(name: str = "valid_iso_date_range") -> pa.Check:
    return pa.Check(
        lambda s: _valid_date_series(s),
        name=name,
        error="Invalid or out-of-range timestamp/date (expected 2020..2026)",
    )


CUSTOMERS_SCHEMA = pa.DataFrameSchema(
    columns={
        "customer_id": pa.Column(str, nullable=False, unique=True),
        "signup_date": pa.Column(str, nullable=False, checks=[_date_check()]),
        "age_band": pa.Column(str, nullable=False, checks=pa.Check.isin(AGE_BANDS)),
        "income_annual": pa.Column(
            float, nullable=False, checks=pa.Check.in_range(1000.0, 5_000_000.0)
        ),
        "employment_type": pa.Column(str, nullable=False, checks=pa.Check.isin(EMPLOYMENT_TYPES)),
        "region": pa.Column(str, nullable=False, checks=pa.Check.isin(REGIONS)),
        "phone_hash": pa.Column(str, nullable=False),
        "address_hash": pa.Column(str, nullable=False),
        "primary_device_hash": pa.Column(str, nullable=False),
        "kyc_tier": pa.Column(str, nullable=False, checks=pa.Check.isin(KYC_TIERS)),
    },
    coerce=True,
)

TRANSACTIONS_SCHEMA = pa.DataFrameSchema(
    columns={
        "tx_id": pa.Column(str, nullable=False, unique=True),
        "customer_id": pa.Column(str, nullable=False),
        "tx_timestamp": pa.Column(str, nullable=False, checks=[_date_check()]),
        "amount": pa.Column(float, nullable=False, checks=pa.Check.gt(0.0)),
        "merchant_id": pa.Column(str, nullable=False),
        "merchant_category": pa.Column(
            str, nullable=False, checks=pa.Check.isin(MERCHANT_CATEGORIES)
        ),
        "channel": pa.Column(str, nullable=False, checks=pa.Check.isin(CHANNELS)),
        "device_id": pa.Column(str, nullable=False),
        "geo_region": pa.Column(str, nullable=False, checks=pa.Check.isin(REGIONS)),
        "is_international": pa.Column(int, nullable=False, checks=pa.Check.isin([0, 1])),
    },
    coerce=True,
)

BUREAU_SCHEMA = pa.DataFrameSchema(
    columns={
        "snapshot_id": pa.Column(str, nullable=False, unique=True),
        "customer_id": pa.Column(str, nullable=False),
        "snapshot_date": pa.Column(str, nullable=False, checks=[_date_check()]),
        "credit_score": pa.Column(float, nullable=False, checks=pa.Check.in_range(300.0, 850.0)),
        "num_open_tradelines": pa.Column(float, nullable=False, checks=pa.Check.ge(0.0)),
        "credit_utilization": pa.Column(float, nullable=False, checks=pa.Check.in_range(0.0, 1.0)),
        "delinquency_30d_count": pa.Column(float, nullable=False, checks=pa.Check.ge(0.0)),
        "delinquency_90d_count": pa.Column(float, nullable=False, checks=pa.Check.ge(0.0)),
        "inquiries_6m": pa.Column(float, nullable=False, checks=pa.Check.ge(0.0)),
        "total_debt": pa.Column(float, nullable=False, checks=pa.Check.ge(0.0)),
    },
    coerce=True,
)

CRM_SCHEMA = pa.DataFrameSchema(
    columns={
        "record_id": pa.Column(str, nullable=False, unique=True),
        "customer_id": pa.Column(str, nullable=False),
        "event_timestamp": pa.Column(str, nullable=False, checks=[_date_check()]),
        "channel": pa.Column(
            str, nullable=False, checks=pa.Check.isin(["call", "email", "chat", "ticket"])
        ),
        "collections_stage": pa.Column(
            str, nullable=False, checks=pa.Check.isin(COLLECTIONS_STAGES)
        ),
        "agent_note": pa.Column(str, nullable=False, checks=pa.Check.str_length(min_value=3)),
    },
    coerce=True,
)

APPLICATIONS_SCHEMA = pa.DataFrameSchema(
    columns={
        "application_id": pa.Column(str, nullable=False, unique=True),
        "customer_id": pa.Column(str, nullable=False),
        "application_timestamp": pa.Column(str, nullable=False, checks=[_date_check()]),
        "loan_amount": pa.Column(float, nullable=False, checks=pa.Check.gt(0.0)),
        "loan_term_months": pa.Column(
            int, nullable=False, checks=pa.Check.isin([12, 24, 36, 48, 60])
        ),
        "purpose": pa.Column(str, nullable=False, checks=pa.Check.isin(LOAN_PURPOSES)),
        "channel": pa.Column(str, nullable=False, checks=pa.Check.isin(APP_CHANNELS)),
        "device_id": pa.Column(str, nullable=False),
        "ip_region": pa.Column(str, nullable=False, checks=pa.Check.isin(REGIONS)),
        "post_app_recovery_score": pa.Column(
            float, nullable=False, checks=pa.Check.in_range(0.0, 1.0)
        ),
        "default_label": pa.Column(int, nullable=False, checks=pa.Check.isin([0, 1])),
        "fraud_label": pa.Column(int, nullable=False, checks=pa.Check.isin([0, 1])),
    },
    coerce=True,
)

POLICIES_SCHEMA = pa.DataFrameSchema(
    columns={
        "doc_id": pa.Column(str, nullable=False, unique=True),
        "title": pa.Column(str, nullable=False),
        "product": pa.Column(str, nullable=False),
        "department": pa.Column(str, nullable=False),
        "access_level": pa.Column(
            str,
            nullable=False,
            checks=pa.Check.isin(
                ["public_internal", "collections_agent", "underwriter", "fraud_investigation_only"]
            ),
        ),
        "version": pa.Column(str, nullable=False),
        "effective_date": pa.Column(str, nullable=False, checks=[_date_check()]),
        "content": pa.Column(str, nullable=False, checks=pa.Check.str_length(min_value=20)),
    },
    coerce=True,
)

TABLE_SCHEMAS: dict[str, tuple[pa.DataFrameSchema, str]] = {
    "customers": (CUSTOMERS_SCHEMA, "customer_id"),
    "transactions": (TRANSACTIONS_SCHEMA, "tx_id"),
    "credit_bureau_snapshots": (BUREAU_SCHEMA, "snapshot_id"),
    "crm_collections": (CRM_SCHEMA, "record_id"),
    "loan_applications": (APPLICATIONS_SCHEMA, "application_id"),
    "policy_documents": (POLICIES_SCHEMA, "doc_id"),
}
