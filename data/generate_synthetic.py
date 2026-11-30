"""Reproducible synthetic data generator for RiskLens.

Generates customers, transactions, credit bureau snapshots, CRM/collections logs,
loan applications (with planted fraud rings, injected data-quality faults, and a
deliberate post-application leakage trap), and 60 metadata-tagged policy/SOP docs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from risklens.config import get_settings
from risklens.logging_utils import get_logger
from risklens.privacy import hash_identifier

logger = get_logger(__name__)

REGIONS = ["NE", "SE", "MW", "SW", "W"]
AGE_BANDS = ["18-24", "25-34", "35-44", "45-54", "55+"]
EMPLOYMENT_TYPES = ["salaried", "self_employed", "contractor", "part_time"]
KYC_TIERS = ["tier_1", "tier_2", "tier_3"]
MERCHANT_CATEGORIES = [
    "groceries",
    "utilities",
    "retail",
    "dining",
    "electronics",
    "travel",
    "gambling",
    "crypto_exchange",
]
CHANNELS = ["app", "web", "pos", "atm"]
APP_CHANNELS = ["app", "web", "partner"]
LOAN_PURPOSES = [
    "debt_consolidation",
    "home_improvement",
    "auto",
    "medical",
    "education",
    "small_biz",
]
COLLECTIONS_STAGES = ["none", "early_reminder", "dpd_30", "dpd_60", "hardship"]


def _vec_hex_ids(prefix: str, indices: np.ndarray, salt: str, length: int = 12) -> np.ndarray:
    """Fast deterministic masked/hashed IDs from integer indices."""
    out = np.empty(len(indices), dtype=object)
    # Vectorized-friendly loop using fast blake2b over short strings
    salt_b = salt.encode("utf-8")
    for i, idx in enumerate(indices):
        h = hashlib.blake2b(f"{prefix}:{idx}".encode(), key=salt_b[:16], digest_size=8).hexdigest()
        out[i] = f"{prefix}_{h[:length]}"
    return out


def _generate_policies() -> pd.DataFrame:
    """Create 60 rich multi-section policy and SOP documents with access levels."""
    templates = [
        # Credit Policy (15 docs)
        (
            "Credit Underwriting Tiers & DTI Thresholds",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v2.4",
        ),
        (
            "Prime Personal Loan Income Verification SOP",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v1.9",
        ),
        (
            "Credit Card Line Assignment & Utilization Caps",
            "credit_card",
            "credit_risk",
            "underwriter",
            "v3.1",
        ),
        (
            "BNPL Micro-Underwriting Bureau Cutoff Policy",
            "bnpl",
            "credit_risk",
            "public_internal",
            "v1.4",
        ),
        (
            "Thin-File & New-to-Credit Alternative Scoring Policy",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v2.0",
        ),
        (
            "Debt Consolidation Loan Refinance Eligibility",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v1.7",
        ),
        (
            "Self-Employed Cashflow Stability Guidelines",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v2.2",
        ),
        (
            "High-Inquiries Velocity Decline Rules",
            "credit_card",
            "credit_risk",
            "underwriter",
            "v1.5",
        ),
        (
            "Adverse Action Notice & Reason Code Standard",
            "all",
            "compliance",
            "public_internal",
            "v3.0",
        ),
        (
            "Manual Underwriting Override Escalation Matrix",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v2.1",
        ),
        (
            "Credit Limit Increase Eligibility & Cooling Period",
            "credit_card",
            "credit_risk",
            "underwriter",
            "v1.8",
        ),
        ("Seasonal BNPL Exposure Cap Policy", "bnpl", "credit_risk", "public_internal", "v1.2"),
        (
            "Joint Application & Co-Borrower Liability Policy",
            "personal_loan",
            "credit_risk",
            "underwriter",
            "v1.3",
        ),
        (
            "Model Risk Management & Champion-Challenger Policy",
            "all",
            "credit_risk",
            "underwriter",
            "v2.5",
        ),
        ("Score Calibration & Cutoff Governance SOP", "all", "credit_risk", "underwriter", "v1.6"),
        # KYC / Compliance (15 docs)
        (
            "Customer Identification Program (CIP) KYC Tiers",
            "all",
            "compliance",
            "public_internal",
            "v4.0",
        ),
        (
            "Enhanced Due Diligence (EDD) High-Risk Triggers",
            "all",
            "compliance",
            "fraud_investigation_only",
            "v2.7",
        ),
        (
            "Sanctions & PEP Screening Escalation Procedure",
            "all",
            "compliance",
            "fraud_investigation_only",
            "v3.2",
        ),
        (
            "Synthetic Identity KYC Document Verification",
            "all",
            "compliance",
            "fraud_investigation_only",
            "v2.1",
        ),
        (
            "PII Hashing, Masking & Data Retention Standard",
            "all",
            "compliance",
            "public_internal",
            "v2.0",
        ),
        (
            "Address & Phone Discrepancy Resolution Playbook",
            "personal_loan",
            "compliance",
            "underwriter",
            "v1.4",
        ),
        (
            "Cross-Border IP & International Spend Monitoring",
            "credit_card",
            "compliance",
            "fraud_investigation_only",
            "v1.9",
        ),
        (
            "SAR Filing Timeline & Confidentiality Protocol",
            "all",
            "compliance",
            "fraud_investigation_only",
            "v3.4",
        ),
        (
            "Electronic Consent & Truth in Lending Disclosures",
            "personal_loan",
            "compliance",
            "public_internal",
            "v2.3",
        ),
        (
            "Fair Lending Disparate Impact Audit Checklist",
            "all",
            "compliance",
            "public_internal",
            "v2.0",
        ),
        (
            "Beneficial Ownership & Small Business KYC SOP",
            "personal_loan",
            "compliance",
            "underwriter",
            "v1.6",
        ),
        (
            "Crypto Exchange Merchant Category Risk Controls",
            "credit_card",
            "compliance",
            "fraud_investigation_only",
            "v1.8",
        ),
        (
            "Gambling Transaction Affordability & Compliance Rule",
            "credit_card",
            "compliance",
            "underwriter",
            "v1.5",
        ),
        ("Data Access RBAC & Audit Logging Policy", "all", "compliance", "public_internal", "v2.2"),
        (
            "Vendor Bureau Feed SLA & Schema Contract",
            "all",
            "compliance",
            "public_internal",
            "v1.1",
        ),
        # Collections Playbook (15 docs)
        (
            "Early Stage Delinquency (1-15 DPD) Outreach Script",
            "personal_loan",
            "collections",
            "collections_agent",
            "v2.6",
        ),
        (
            "30 DPD Collections Escalation & Cure Options",
            "personal_loan",
            "collections",
            "collections_agent",
            "v3.0",
        ),
        (
            "60+ DPD Hardship & Temporary Forbearance Playbook",
            "personal_loan",
            "collections",
            "collections_agent",
            "v2.8",
        ),
        (
            "BNPL Missed Installment Auto-Retry & Reminder SOP",
            "bnpl",
            "collections",
            "collections_agent",
            "v1.9",
        ),
        (
            "Credit Card Minimum Payment Restructuring Guide",
            "credit_card",
            "collections",
            "collections_agent",
            "v2.1",
        ),
        (
            "Hardship Documentation & Income Loss Verification",
            "all",
            "collections",
            "collections_agent",
            "v2.4",
        ),
        (
            "Promise-to-Pay (PTP) Tracking & Broken PTP Rules",
            "all",
            "collections",
            "collections_agent",
            "v1.7",
        ),
        (
            "FDCPA & TCPA Contact Frequency & Quiet Hours SOP",
            "all",
            "collections",
            "collections_agent",
            "v3.3",
        ),
        (
            "Cease and Desist & Attorney Representation Handling",
            "all",
            "collections",
            "collections_agent",
            "v2.9",
        ),
        (
            "Deceased Account & Estate Notification Workflow",
            "all",
            "collections",
            "collections_agent",
            "v1.5",
        ),
        (
            "Bankruptcy Notice Freeze & Account Tagging SOP",
            "all",
            "collections",
            "collections_agent",
            "v2.2",
        ),
        (
            "Settlement Offer Authority Matrix by DPD Bucket",
            "personal_loan",
            "collections",
            "collections_agent",
            "v2.0",
        ),
        (
            "Charge-Off Criteria at 120 DPD & Recovery Handoff",
            "all",
            "collections",
            "collections_agent",
            "v2.5",
        ),
        (
            "CRM Agent Note Taxonomy & Quality Assurance",
            "all",
            "collections",
            "collections_agent",
            "v1.8",
        ),
        (
            "Disaster Relief Emergency Forbearance Protocol",
            "all",
            "collections",
            "collections_agent",
            "v1.4",
        ),
        # Fraud Escalation Rules (15 docs)
        (
            "Device Fingerprinting & Shared Device Ring Detection",
            "all",
            "fraud_ops",
            "fraud_investigation_only",
            "v3.1",
        ),
        (
            "Connected Component Fraud Ring Containment SOP",
            "all",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.6",
        ),
        (
            "Account Takeover (ATO) Immediate Freeze Protocol",
            "credit_card",
            "fraud_ops",
            "fraud_investigation_only",
            "v3.0",
        ),
        (
            "First-Party Bust-Out Fraud Identification Guide",
            "credit_card",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.3",
        ),
        (
            "Velocity Spike Alert Triage & 24h SLA Playbook",
            "personal_loan",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.0",
        ),
        (
            "Shared Phone & Address Graph Threshold Rules",
            "all",
            "fraud_ops",
            "fraud_investigation_only",
            "v1.9",
        ),
        (
            "Geo-IP Mismatch & VPN Proxy Challenge Matrix",
            "bnpl",
            "fraud_ops",
            "underwriter",
            "v1.7",
        ),
        (
            "Manual Fraud Review Queue Prioritization Policy",
            "all",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.2",
        ),
        (
            "Friendly Fraud vs True Third-Party Dispute SOP",
            "credit_card",
            "fraud_ops",
            "collections_agent",
            "v1.6",
        ),
        (
            "Merchant Collusion & High-Risk MCC Blocking Rules",
            "credit_card",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.4",
        ),
        (
            "Post-Funding Fraud Clawback & Recovery Playbook",
            "personal_loan",
            "fraud_ops",
            "fraud_investigation_only",
            "v1.8",
        ),
        (
            "Identity Theft Victim Restoration & Affidavit SOP",
            "all",
            "fraud_ops",
            "underwriter",
            "v2.1",
        ),
        (
            "Biometric Step-Up Authentication Trigger Rules",
            "all",
            "fraud_ops",
            "public_internal",
            "v1.5",
        ),
        (
            "Sim-Swap & Phone Port-Out Fraud Escalation",
            "all",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.0",
        ),
        (
            "Law Enforcement Subpoena & Evidence Preservation",
            "all",
            "fraud_ops",
            "fraud_investigation_only",
            "v2.7",
        ),
    ]
    assert len(templates) == 60

    rows: list[dict[str, Any]] = []
    for idx, (title, product, dept, access_level, version) in enumerate(templates, start=1):
        doc_id = f"DOC_{idx:03d}"
        effective_date = f"2025-{(idx % 12) + 1:02d}-01"
        content = _build_policy_body(doc_id, title, product, dept, access_level, version, idx)
        rows.append(
            {
                "doc_id": doc_id,
                "title": title,
                "product": product,
                "department": dept,
                "access_level": access_level,
                "version": version,
                "effective_date": effective_date,
                "content": content,
            }
        )
    return pd.DataFrame(rows)


def _build_policy_body(
    doc_id: str,
    title: str,
    product: str,
    dept: str,
    access_level: str,
    version: str,
    idx: int,
) -> str:
    """Build deterministic multi-section policy content tailored to each topic."""
    max_dti = 36 + (idx % 4) * 3
    min_fico = 580 + (idx % 5) * 20
    sla_hours = 4 + (idx % 6) * 4
    ring_threshold = 3 + (idx % 3)

    if dept == "credit_risk":
        specifics = (
            f"For {product} applications, standard automated approval requires a bureau credit score "
            f"of at least {min_fico}, debt-to-income (DTI) ratio below {max_dti}%, and zero 90+ DPD "
            f"delinquencies in the trailing 12 months. Credit utilization above 80% triggers a mandatory "
            f"secondary affordability check or loan amount step-down of 25%. Applications with 4 or more "
            f"hard inquiries in 6 months must route to manual underwriter review within {sla_hours} hours."
        )
        controls = (
            "Point-in-time feature cutoffs apply strictly at application_timestamp. Post-application "
            "recovery or collections outcomes must never be referenced during underwriting. Override "
            "approvals require documented income proof and Senior Credit Officer sign-off."
        )
    elif dept == "collections":
        specifics = (
            f"Agents handling {product} accounts under {title} must verify two masked customer identifiers "
            f"before discussing balances. At 30 DPD, offer a structured Promise-to-Pay (PTP) or 60-day "
            f"hardship modification if income disruption is documented. Contact frequency must not exceed "
            f"3 outbound attempts per 7-day rolling window, respecting 08:00-21:00 local quiet hours."
        )
        controls = (
            f"If an agent detects potential third-party identity theft or hardship dispute, pause automated "
            f"dialer outreach immediately, log code COLL-{idx:02d} in CRM notes, and escalate within {sla_hours} hours. "
            f"Settlement offers below 65% of principal require Team Lead approval."
        )
    elif dept == "fraud_ops":
        specifics = (
            f"Under {title}, investigators evaluate entity-resolution graph signals including shared device "
            f"clusters, linked phone hashes, and common address hashes. Any connected component with "
            f"size >= {ring_threshold} or shared_device_count >= 2 coupled with 7-day velocity spikes "
            f"triggers an automatic fraud hold (Hold Code FRD-{idx:02d}) and step-up verification."
        )
        controls = (
            f"Investigations classified as {access_level} must not be exposed to collections or front-line "
            f"support agents to prevent tipping off suspected rings. Triage SLA is {sla_hours} hours, and "
            f"confirmed ring accounts must be frozen across all linked customer_id nodes."
        )
    else:  # compliance
        specifics = (
            f"Compliance standard {doc_id} ({title}) mandates Tier-2 or Tier-3 KYC verification prior to "
            f"funding for {product}. Direct identifiers (phone, address, device IDs) must be stored as salted "
            f"HMAC-SHA256 hashes, and API audit logs must record caller role, timestamp, and retrieved doc IDs."
        )
        controls = (
            f"Exceptions require Compliance Officer approval within {sla_hours} hours. High-risk crypto_exchange "
            f"or gambling spend exceeding 30% of 90-day volume or unverified international IP mismatches "
            f"must trigger Enhanced Due Diligence (EDD) code CMP-{idx:02d}."
        )

    return (
        f"# {doc_id}: {title}\n"
        f"Metadata: Product={product} | Department={dept} | Access={access_level} | Version={version}\n\n"
        f"## 1. Purpose and Scope\n"
        f"This standard operating procedure defines enforceable rules for {title} covering {product} "
        f"within the {dept} function. All automated scoring and agent workflows must comply with {version}.\n\n"
        f"## 2. Operational Thresholds and Decision Rules\n"
        f"{specifics}\n\n"
        f"## 3. Escalation, Controls, and Auditability\n"
        f"{controls}\n"
    )


def generate_synthetic_dataset(
    n_customers: int = 200_000,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate the complete synthetic RiskLens dataset and save to Parquet/JSONL."""
    settings = get_settings()
    out_dir = output_dir or settings.resolved_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    salt = settings.hash_salt

    rng = np.random.default_rng(seed)
    logger.info(
        "Starting synthetic data generation",
        extra={
            "extra_fields": {"n_customers": n_customers, "seed": seed, "output_dir": str(out_dir)}
        },
    )

    # ------------------------------------------------------------------
    # 1. Customers (~n_customers) + Planted Fraud Rings
    # ------------------------------------------------------------------
    cust_idx = np.arange(n_customers)
    customer_ids = _vec_hex_ids("cust", cust_idx, salt, length=12)

    signup_offsets = rng.integers(0, 540, size=n_customers)
    base_signup = np.datetime64("2024-01-01")
    signup_dates = (base_signup + signup_offsets.astype("timedelta64[D]")).astype(str)

    age_band = rng.choice(AGE_BANDS, size=n_customers, p=[0.14, 0.31, 0.27, 0.17, 0.11])
    employment = rng.choice(EMPLOYMENT_TYPES, size=n_customers, p=[0.62, 0.16, 0.12, 0.10])
    region = rng.choice(REGIONS, size=n_customers, p=[0.22, 0.24, 0.19, 0.17, 0.18])
    kyc_tier = rng.choice(KYC_TIERS, size=n_customers, p=[0.18, 0.54, 0.28])

    income_base = rng.lognormal(mean=10.95, sigma=0.48, size=n_customers)
    emp_mult = np.where(
        employment == "salaried", 1.12, np.where(employment == "part_time", 0.65, 0.95)
    )
    income_annual = np.round(np.clip(income_base * emp_mult, 18_000, 450_000), 2)

    phone_hashes = _vec_hex_ids("phn", cust_idx, salt, length=12)
    address_hashes = _vec_hex_ids("adr", cust_idx, salt, length=12)
    device_hashes = _vec_hex_ids("dev", cust_idx, salt, length=12)

    # Plant fraud rings: clusters of 3-10 customers sharing devices/phones/addresses
    n_rings = max(4, n_customers // 500)
    is_ring_member = np.zeros(n_customers, dtype=bool)
    ring_pool_size = min(n_customers, n_rings * 6)
    ring_candidates = rng.choice(n_customers, size=ring_pool_size, replace=False)
    cursor = 0
    for r_id in range(n_rings):
        ring_size = int(rng.integers(3, 9))
        if cursor + ring_size > len(ring_candidates):
            break
        members = ring_candidates[cursor : cursor + ring_size]
        cursor += ring_size
        is_ring_member[members] = True
        shared_dev = hash_identifier(f"ring_dev_{r_id}", salt, 12)
        shared_phn = hash_identifier(f"ring_phn_{r_id}", salt, 12)
        shared_adr = hash_identifier(f"ring_adr_{r_id}", salt, 12)
        # Share device across most ring members, phone/address across overlapping subgroups
        device_hashes[members] = f"dev_{shared_dev}"
        half = max(2, ring_size // 2)
        phone_hashes[members[:half]] = f"phn_{shared_phn}"
        address_hashes[members[1:]] = f"adr_{shared_adr}"

    customers_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "signup_date": signup_dates,
            "age_band": age_band,
            "income_annual": income_annual,
            "employment_type": employment,
            "region": region,
            "phone_hash": phone_hashes,
            "address_hash": address_hashes,
            "primary_device_hash": device_hashes,
            "kyc_tier": kyc_tier,
        }
    )

    # Latent customer credit quality factor
    latent_credit_risk = (
        -0.000012 * (income_annual - 60_000)
        + np.where(employment == "part_time", 0.55, 0.0)
        + np.where(kyc_tier == "tier_1", 0.35, 0.0)
        + rng.normal(0, 0.65, size=n_customers)
    )

    # ------------------------------------------------------------------
    # 2. Loan Applications (~65% of customers apply in 2025-01-01..2025-12-31)
    # ------------------------------------------------------------------
    n_apps = max(200, int(round(n_customers * 0.65)))
    app_cust_indices = rng.choice(n_customers, size=n_apps, replace=True)
    app_ids = _vec_hex_ids("app", np.arange(n_apps), salt, length=12)

    # Strict timeline across 2025 so time-based split has months 1-8 train, 9-10 val, 11-12 test
    app_day_offsets = rng.integers(0, 364, size=n_apps)
    app_sec_offsets = rng.integers(0, 86400, size=n_apps)
    app_ts_np = (
        np.datetime64("2025-01-01T00:00:00")
        + app_day_offsets.astype("timedelta64[D]")
        + app_sec_offsets.astype("timedelta64[s]")
    )
    app_timestamps = pd.to_datetime(app_ts_np).strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()

    app_income = income_annual[app_cust_indices]
    loan_amount = np.round(
        np.clip(app_income * rng.uniform(0.08, 0.45, size=n_apps), 1000, 60000), 2
    )
    loan_term = rng.choice([12, 24, 36, 48, 60], size=n_apps, p=[0.12, 0.25, 0.35, 0.16, 0.12])
    purpose = rng.choice(LOAN_PURPOSES, size=n_apps, p=[0.36, 0.18, 0.16, 0.10, 0.10, 0.10])
    app_channel = rng.choice(APP_CHANNELS, size=n_apps, p=[0.52, 0.36, 0.12])

    app_device = device_hashes[app_cust_indices].copy()
    app_ip_region = region[app_cust_indices].copy()

    # Ring members and a few fraudulent apps get cross-region IP mismatches
    app_ring = is_ring_member[app_cust_indices]
    ip_mismatch = app_ring & (rng.random(n_apps) < 0.72)
    app_ip_region[ip_mismatch] = rng.choice(REGIONS, size=int(ip_mismatch.sum()))

    # ------------------------------------------------------------------
    # 3. Credit Bureau Snapshots (1.5x customers; at least 1 pre-app snapshot)
    # ------------------------------------------------------------------
    n_bureau_extra = max(100, n_customers // 2)
    n_bureau = n_customers + n_bureau_extra
    b_cust_idx = np.concatenate(
        [cust_idx, rng.choice(n_customers, size=n_bureau_extra, replace=True)]
    )
    b_ids = _vec_hex_ids("bur", np.arange(n_bureau), salt, length=12)

    # First snapshot in 2024-10..2024-12 (always before 2025 applications), extra in 2025
    b_days_1 = rng.integers(0, 90, size=n_customers)
    b_days_2 = rng.integers(91, 420, size=n_bureau_extra)
    b_dates = (
        np.datetime64("2024-10-01") + np.concatenate([b_days_1, b_days_2]).astype("timedelta64[D]")
    ).astype(str)

    b_risk = latent_credit_risk[b_cust_idx]
    credit_score = np.round(
        np.clip(705 - 52 * b_risk + rng.normal(0, 35, size=n_bureau), 320, 850), 0
    )
    num_open_tradelines = np.clip(rng.poisson(5.2, size=n_bureau), 0, 28).astype(float)
    credit_utilization = np.round(
        np.clip(0.28 + 0.14 * b_risk + rng.normal(0, 0.16, size=n_bureau), 0.01, 0.99), 4
    )
    delinq_30d = np.clip(rng.poisson(np.exp(-1.5 + 0.65 * b_risk)), 0, 8).astype(float)
    delinq_90d = np.clip(rng.poisson(np.exp(-2.4 + 0.75 * b_risk)), 0, 5).astype(float)
    inquiries_6m = np.clip(rng.poisson(np.exp(0.1 + 0.4 * b_risk)), 0, 12).astype(float)
    total_debt = np.round(
        np.clip(
            income_annual[b_cust_idx] * (0.22 + 0.25 * credit_utilization)
            + rng.normal(0, 2500, size=n_bureau),
            0,
            350_000,
        ),
        2,
    )

    bureau_df = pd.DataFrame(
        {
            "snapshot_id": b_ids,
            "customer_id": customer_ids[b_cust_idx],
            "snapshot_date": b_dates,
            "credit_score": credit_score,
            "num_open_tradelines": num_open_tradelines,
            "credit_utilization": credit_utilization,
            "delinquency_30d_count": delinq_30d,
            "delinquency_90d_count": delinq_90d,
            "inquiries_6m": inquiries_6m,
            "total_debt": total_debt,
        }
    )

    # ------------------------------------------------------------------
    # 4. Transactions (~6 per customer; concentrated before & slightly after apps)
    # ------------------------------------------------------------------
    tx_per_cust = 6
    n_tx = n_customers * tx_per_cust
    tx_cust_idx = np.repeat(cust_idx, tx_per_cust)
    tx_ids = _vec_hex_ids("tx", np.arange(n_tx), salt, length=14)

    tx_day_offsets = rng.integers(0, 420, size=n_tx)
    tx_sec_offsets = rng.integers(0, 86400, size=n_tx)
    tx_ts_np = (
        np.datetime64("2024-11-01T00:00:00")
        + tx_day_offsets.astype("timedelta64[D]")
        + tx_sec_offsets.astype("timedelta64[s]")
    )
    tx_timestamps = pd.to_datetime(tx_ts_np).strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy()

    tx_ring = is_ring_member[tx_cust_idx]
    tx_risk = latent_credit_risk[tx_cust_idx]

    # Risky & ring accounts transact more in gambling/crypto/electronics and international
    high_risk_tx = (tx_risk > 0.6) | tx_ring
    cat_probs_normal = [0.28, 0.16, 0.24, 0.16, 0.08, 0.05, 0.02, 0.01]
    cat_probs_risky = [0.14, 0.08, 0.18, 0.10, 0.17, 0.08, 0.13, 0.12]
    cats_normal = rng.choice(MERCHANT_CATEGORIES, size=n_tx, p=cat_probs_normal)
    cats_risky = rng.choice(MERCHANT_CATEGORIES, size=n_tx, p=cat_probs_risky)
    merchant_cat = np.where(high_risk_tx, cats_risky, cats_normal)

    tx_amount = np.round(
        np.clip(
            rng.lognormal(mean=4.0, sigma=0.85, size=n_tx)
            * np.where(high_risk_tx, 1.45, 1.0)
            * (income_annual[tx_cust_idx] / 65_000) ** 0.35,
            3.0,
            15_000.0,
        ),
        2,
    )
    merchant_pool = _vec_hex_ids("mrc", np.arange(500), salt, length=10)
    tx_merchants = rng.choice(merchant_pool, size=n_tx)
    tx_channels = rng.choice(CHANNELS, size=n_tx, p=[0.38, 0.27, 0.28, 0.07])
    tx_devices = device_hashes[tx_cust_idx].copy()
    tx_geo = region[tx_cust_idx].copy()
    intl_prob = np.where(tx_ring, 0.35, np.where(tx_risk > 0.5, 0.12, 0.04))
    is_intl = (rng.random(n_tx) < intl_prob).astype(int)
    geo_shift = (is_intl == 1) | (tx_ring & (rng.random(n_tx) < 0.45))
    tx_geo[geo_shift] = rng.choice(REGIONS, size=int(geo_shift.sum()))

    transactions_df = pd.DataFrame(
        {
            "tx_id": tx_ids,
            "customer_id": customer_ids[tx_cust_idx],
            "tx_timestamp": tx_timestamps,
            "amount": tx_amount,
            "merchant_id": tx_merchants,
            "merchant_category": merchant_cat,
            "channel": tx_channels,
            "device_id": tx_devices,
            "geo_region": tx_geo,
            "is_international": is_intl,
        }
    )

    # ------------------------------------------------------------------
    # 5. CRM & Collections Records (~0.35 * n_customers)
    # ------------------------------------------------------------------
    n_crm = max(100, int(round(n_customers * 0.35)))
    crm_cust_idx = rng.choice(n_customers, size=n_crm, replace=True)
    crm_ids = _vec_hex_ids("crm", np.arange(n_crm), salt, length=12)
    crm_days = rng.integers(0, 390, size=n_crm)
    crm_ts = (
        pd.to_datetime(np.datetime64("2024-11-01T00:00:00") + crm_days.astype("timedelta64[D]"))
        .strftime("%Y-%m-%dT%H:%M:%SZ")
        .to_numpy()
    )
    crm_channels = rng.choice(
        ["call", "email", "chat", "ticket"], size=n_crm, p=[0.35, 0.30, 0.20, 0.15]
    )

    crm_risk = latent_credit_risk[crm_cust_idx]
    crm_ring = is_ring_member[crm_cust_idx]
    stage_idx = np.where(
        crm_risk > 1.0,
        rng.choice([2, 3, 4], size=n_crm, p=[0.4, 0.35, 0.25]),
        np.where(
            crm_risk > 0.2,
            rng.choice([0, 1, 2], size=n_crm, p=[0.3, 0.5, 0.2]),
            rng.choice([0, 1], size=n_crm, p=[0.75, 0.25]),
        ),
    )
    crm_stages = np.array(COLLECTIONS_STAGES)[stage_idx]

    note_templates = {
        "none": [
            "Routine inquiry regarding repayment schedule and autopay enrollment.",
            "Customer confirmed billing preferences and updated email notification opt-in.",
            "Pre-application product eligibility question answered per public credit policy.",
        ],
        "early_reminder": [
            "Sent courtesy reminder for upcoming due date; customer acknowledged payment.",
            "Customer requested two-day grace period before payroll deposit clears.",
            "Inbound chat asking about autopay retry timing after insufficient funds alert.",
        ],
        "dpd_30": [
            "Account at 30 DPD; customer cited temporary medical bill and requested PTP.",
            "Promise-to-pay logged for Friday; advised on late fee waiver eligibility.",
            "Second outreach attempt at 30 DPD; partial payment discussed per playbook.",
        ],
        "dpd_60": [
            "Account reached 60 DPD; escalated for hardship modification review.",
            "Broken PTP recorded; customer experiencing reduced contractor hours.",
            "Discussed 60-day forbearance options and income loss documentation requirements.",
        ],
        "hardship": [
            "Hardship assistance packet issued; temporary payment reduction approved.",
            "Customer submitted employment disruption letter; account placed on hardship hold.",
            "Collections workout plan active under hardship policy guidelines.",
        ],
    }
    fraud_notes = [
        "Customer reported unrecognized device login and requested immediate credential reset.",
        "Multiple linked accounts flagged on same phone hash during verification callback.",
        "Address mismatch noticed on inbound verification call; escalated to fraud ops.",
    ]

    agent_notes = np.empty(n_crm, dtype=object)
    for i in range(n_crm):
        if crm_ring[i] and rng.random() < 0.6:
            agent_notes[i] = fraud_notes[int(rng.integers(0, len(fraud_notes)))]
        else:
            st = crm_stages[i]
            choices = note_templates[st]
            agent_notes[i] = choices[int(rng.integers(0, len(choices)))]

    crm_df = pd.DataFrame(
        {
            "record_id": crm_ids,
            "customer_id": customer_ids[crm_cust_idx],
            "event_timestamp": crm_ts,
            "channel": crm_channels,
            "collections_stage": crm_stages,
            "agent_note": agent_notes,
        }
    )

    # ------------------------------------------------------------------
    # 6. Realistic Default (~6-8%) & Fraud (~1-2%) Labels + Leakage Trap
    # ------------------------------------------------------------------
    # Join each application's customer-level baseline credit attributes for label generation
    cust_first_bureau = bureau_df.sort_values("snapshot_date").drop_duplicates(
        "customer_id", keep="first"
    )
    cust_score_map = cust_first_bureau.set_index("customer_id")["credit_score"].to_dict()
    cust_util_map = cust_first_bureau.set_index("customer_id")["credit_utilization"].to_dict()
    cust_d30_map = cust_first_bureau.set_index("customer_id")["delinquency_30d_count"].to_dict()

    app_cust_ids = customer_ids[app_cust_indices]
    app_score = np.array([cust_score_map[cid] for cid in app_cust_ids])
    app_util = np.array([cust_util_map[cid] for cid in app_cust_ids])
    app_d30 = np.array([cust_d30_map[cid] for cid in app_cust_ids])
    app_dti = loan_amount / np.maximum(app_income, 1.0)

    default_logit = (
        -2.75
        + 0.015 * (660 - app_score)
        + 1.65 * (app_util - 0.35)
        + 0.55 * app_d30
        + 2.1 * (app_dti - 0.25)
        + 0.45 * latent_credit_risk[app_cust_indices]
        + rng.normal(0, 0.35, size=n_apps)
    )
    default_prob = 1.0 / (1.0 + np.exp(-default_logit))
    # Calibrate intercept lightly to stay squarely in 6-8%
    default_label = (rng.random(n_apps) < default_prob).astype(int)

    # Fraud label (~1.5%): heavily driven by fraud-ring membership & IP mismatch
    fraud_logit = (
        -5.35
        + 3.65 * app_ring.astype(float)
        + 1.65 * ip_mismatch.astype(float)
        + 0.85 * (kyc_tier[app_cust_indices] == "tier_1").astype(float)
        + rng.normal(0, 0.3, size=n_apps)
    )
    fraud_prob = 1.0 / (1.0 + np.exp(-fraud_logit))
    fraud_label = (rng.random(n_apps) < fraud_prob).astype(int)

    # Deliberate data-leakage trap: post-application recovery score computed from outcome!
    post_app_recovery_score = np.round(
        np.clip(
            0.12 + 0.72 * default_label + 0.15 * fraud_label + rng.normal(0, 0.08, size=n_apps),
            0.0,
            1.0,
        ),
        4,
    )

    applications_df = pd.DataFrame(
        {
            "application_id": app_ids,
            "customer_id": app_cust_ids,
            "application_timestamp": app_timestamps,
            "loan_amount": loan_amount,
            "loan_term_months": loan_term,
            "purpose": purpose,
            "channel": app_channel,
            "device_id": app_device,
            "ip_region": app_ip_region,
            "post_app_recovery_score": post_app_recovery_score,
            "default_label": default_label,
            "fraud_label": fraud_label,
        }
    )

    # ------------------------------------------------------------------
    # 7. Inject Data-Quality Faults (~0.5% per table for validation to catch)
    # ------------------------------------------------------------------
    fault_counts: dict[str, int] = {}

    # Customers faults: null income, duplicate row
    n_c_faults = max(3, n_customers // 400)
    bad_cust_rows = customers_df.iloc[:n_c_faults].copy()
    bad_cust_rows.iloc[0, bad_cust_rows.columns.get_loc("signup_date")] = "2099-13-45"
    if len(bad_cust_rows) > 1:
        bad_cust_rows.iloc[1:, bad_cust_rows.columns.get_loc("income_annual")] = np.nan
    customers_df = pd.concat([customers_df, bad_cust_rows], ignore_index=True)
    fault_counts["customers"] = n_c_faults

    # Transactions faults: negative amounts, bad dates, duplicate tx_ids
    n_t_faults = max(5, n_tx // 400)
    bad_tx_rows = transactions_df.iloc[:n_t_faults].copy()
    bad_tx_rows.iloc[0, bad_tx_rows.columns.get_loc("tx_timestamp")] = "not-a-date"
    if len(bad_tx_rows) > 1:
        bad_tx_rows.iloc[1:, bad_tx_rows.columns.get_loc("amount")] = -125.50
    transactions_df = pd.concat([transactions_df, bad_tx_rows], ignore_index=True)
    fault_counts["transactions"] = n_t_faults

    # Bureau faults: credit_score out of [300, 850] and nulls
    n_b_faults = max(3, n_bureau // 400)
    bad_b_rows = bureau_df.iloc[:n_b_faults].copy()
    bad_b_rows.iloc[0, bad_b_rows.columns.get_loc("credit_score")] = 999.0
    if len(bad_b_rows) > 1:
        bad_b_rows.iloc[1:, bad_b_rows.columns.get_loc("credit_score")] = np.nan
    bureau_df = pd.concat([bureau_df, bad_b_rows], ignore_index=True)
    fault_counts["credit_bureau_snapshots"] = n_b_faults

    # Applications faults: negative loan_amount, bad timestamp, duplicate application_id
    n_a_faults = max(3, n_apps // 400)
    bad_a_rows = applications_df.iloc[:n_a_faults].copy()
    bad_a_rows.iloc[0, bad_a_rows.columns.get_loc("application_timestamp")] = "2099-01-01T00:00:00Z"
    if len(bad_a_rows) > 1:
        bad_a_rows.iloc[1:, bad_a_rows.columns.get_loc("loan_amount")] = -500.0
    applications_df = pd.concat([applications_df, bad_a_rows], ignore_index=True)
    fault_counts["loan_applications"] = n_a_faults

    # CRM faults: null agent_note + bad timestamp
    n_crm_faults = max(2, n_crm // 400)
    bad_crm_rows = crm_df.iloc[:n_crm_faults].copy()
    bad_crm_rows.iloc[0, bad_crm_rows.columns.get_loc("event_timestamp")] = "bad-timestamp"
    if len(bad_crm_rows) > 1:
        bad_crm_rows.iloc[1:, bad_crm_rows.columns.get_loc("agent_note")] = None
    crm_df = pd.concat([crm_df, bad_crm_rows], ignore_index=True)
    fault_counts["crm_collections"] = n_crm_faults

    # ------------------------------------------------------------------
    # 8. Policy / SOP Documents (~60)
    # ------------------------------------------------------------------
    policies_df = _generate_policies()

    # Save Parquet & JSONL outputs
    customers_df.to_parquet(out_dir / "customers.parquet", index=False)
    transactions_df.to_parquet(out_dir / "transactions.parquet", index=False)
    bureau_df.to_parquet(out_dir / "credit_bureau_snapshots.parquet", index=False)
    crm_df.to_parquet(out_dir / "crm_collections.parquet", index=False)
    applications_df.to_parquet(out_dir / "loan_applications.parquet", index=False)
    policies_df.to_parquet(out_dir / "policy_documents.parquet", index=False)
    policies_df.to_json(out_dir / "policy_documents.jsonl", orient="records", lines=True)

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "n_customers_clean": int(n_customers),
        "n_customers_total": int(len(customers_df)),
        "n_transactions_total": int(len(transactions_df)),
        "n_bureau_total": int(len(bureau_df)),
        "n_crm_total": int(len(crm_df)),
        "n_applications_total": int(len(applications_df)),
        "n_policies": int(len(policies_df)),
        "n_fraud_rings_planted": int(n_rings),
        "n_ring_members": int(is_ring_member.sum()),
        "default_rate_clean": float(default_label.mean()),
        "fraud_rate_clean": float(fraud_label.mean()),
        "injected_fault_counts": fault_counts,
        "planted_leakage_feature": "post_app_recovery_score",
    }
    (out_dir / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    logger.info("Synthetic data generation complete", extra={"extra_fields": manifest})
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RiskLens synthetic dataset.")
    parser.add_argument("--n-customers", type=int, default=get_settings().n_customers)
    parser.add_argument("--seed", type=int, default=get_settings().seed)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    manifest = generate_synthetic_dataset(
        n_customers=args.n_customers,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
