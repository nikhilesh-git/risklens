"""Semi-automatic 90-question labelled RAG evaluation set builder."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from risklens.rag.chunker import DocumentChunk


def _role_for_access_level(access_level: str) -> str:
    if access_level == "fraud_investigation_only":
        return "fraud_investigator"
    if access_level == "underwriter":
        return "underwriter"
    if access_level == "collections_agent":
        return "collections_agent"
    return "public_internal"


def _extract_rule_code(content: str) -> str | None:
    m = re.search(r"\b(?:FRD|COLL|CMP)-\d{2}\b", content)
    return m.group(0) if m else None


def build_rag_eval_set(
    policies_df: pd.DataFrame,
    output_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Build 90 labelled evaluation questions with gold doc IDs and answer-grounding phrases."""
    questions: list[dict[str, Any]] = []

    # 1. 60 document-specific operational threshold / control questions (1 per doc)
    for _idx, row in policies_df.iterrows():
        doc_id = str(row["doc_id"])
        title = str(row["title"])
        dept = str(row["department"])
        product = str(row["product"])
        access_level = str(row["access_level"])
        content = str(row["content"])
        role = _role_for_access_level(access_level)

        if dept == "credit_risk":
            query = f"What are the credit score, DTI, and inquiry review thresholds for {title} ({product})?"
            gold_phrase = "Operational Thresholds and Decision Rules"
        elif dept == "collections":
            code = _extract_rule_code(content) or "PTP"
            query = f"Under {title}, what outreach limits and escalation code ({code}) apply for {product}?"
            gold_phrase = code
        elif dept == "fraud_ops":
            code = _extract_rule_code(content) or "graph"
            query = f"What graph signals, hold code ({code}), and SLA govern {title}?"
            gold_phrase = code
        else:
            query = f"What KYC, compliance controls, and audit logging rules apply in {title}?"
            gold_phrase = "Operational Thresholds and Decision Rules"

        questions.append(
            {
                "question_id": f"Q_{len(questions) + 1:03d}",
                "query": query,
                "role": role,
                "gold_doc_ids": [doc_id],
                "gold_phrase": gold_phrase,
                "category": f"{dept}_threshold",
            }
        )

    # 2. 30 natural-language scenario queries targeting specific SOPs
    scenario_specs = [
        (
            "DOC_001",
            "underwriter",
            "personal loan DTI threshold and minimum bureau credit score for automated approval",
            "debt-to-income",
        ),
        (
            "DOC_003",
            "underwriter",
            "credit card line assignment utilization cap above 80 percent step-down",
            "utilization above 80%",
        ),
        (
            "DOC_005",
            "underwriter",
            "thin file alternative scoring policy for personal loans",
            "Thin-File",
        ),
        (
            "DOC_009",
            "public_internal",
            "adverse action notice and reason code compliance standard",
            "Adverse Action",
        ),
        (
            "DOC_014",
            "underwriter",
            "model risk management champion challenger policy governance",
            "Champion-Challenger",
        ),
        (
            "DOC_016",
            "public_internal",
            "customer identification program CIP KYC verification tiers",
            "Customer Identification Program",
        ),
        (
            "DOC_017",
            "fraud_investigator",
            "enhanced due diligence EDD high-risk triggers",
            "Enhanced Due Diligence",
        ),
        (
            "DOC_019",
            "fraud_investigator",
            "synthetic identity KYC document verification procedure",
            "Synthetic Identity",
        ),
        (
            "DOC_020",
            "public_internal",
            "PII hashing masking HMAC-SHA256 and data retention standard",
            "HMAC-SHA256",
        ),
        (
            "DOC_023",
            "fraud_investigator",
            "SAR filing timeline and confidentiality protocol",
            "SAR Filing",
        ),
        (
            "DOC_027",
            "fraud_investigator",
            "crypto exchange merchant category 30 percent risk controls",
            "crypto_exchange",
        ),
        (
            "DOC_029",
            "public_internal",
            "data access RBAC and API audit logging policy",
            "audit logs",
        ),
        (
            "DOC_031",
            "collections_agent",
            "early stage delinquency 1 to 15 DPD outreach script",
            "Early Stage Delinquency",
        ),
        (
            "DOC_032",
            "collections_agent",
            "30 DPD collections escalation and promise to pay cure options",
            "30 DPD",
        ),
        (
            "DOC_033",
            "collections_agent",
            "60 DPD hardship and temporary forbearance playbook",
            "forbearance",
        ),
        (
            "DOC_037",
            "collections_agent",
            "promise to pay PTP tracking and broken PTP rules",
            "Promise-to-Pay",
        ),
        (
            "DOC_038",
            "collections_agent",
            "FDCPA TCPA contact frequency max 3 attempts and quiet hours",
            "quiet hours",
        ),
        (
            "DOC_042",
            "collections_agent",
            "settlement offer authority matrix below 65 percent of principal",
            "65% of principal",
        ),
        (
            "DOC_043",
            "collections_agent",
            "charge-off criteria at 120 DPD and recovery handoff",
            "120 DPD",
        ),
        (
            "DOC_046",
            "fraud_investigator",
            "device fingerprinting and shared device ring detection rules",
            "Shared Device Ring",
        ),
        (
            "DOC_047",
            "fraud_investigator",
            "connected component fraud ring containment SOP",
            "connected component",
        ),
        (
            "DOC_048",
            "fraud_investigator",
            "account takeover ATO immediate freeze protocol",
            "Account Takeover",
        ),
        (
            "DOC_049",
            "fraud_investigator",
            "first-party bust-out fraud identification guide",
            "Bust-Out Fraud",
        ),
        (
            "DOC_050",
            "fraud_investigator",
            "velocity spike alert triage and 24h SLA playbook",
            "Velocity Spike",
        ),
        (
            "DOC_051",
            "fraud_investigator",
            "shared phone and address graph threshold rules",
            "Shared Phone",
        ),
        (
            "DOC_052",
            "underwriter",
            "geo-IP mismatch and VPN proxy challenge matrix for BNPL",
            "Geo-IP Mismatch",
        ),
        (
            "DOC_054",
            "collections_agent",
            "friendly fraud vs true third-party dispute SOP",
            "Friendly Fraud",
        ),
        (
            "DOC_056",
            "fraud_investigator",
            "post-funding fraud clawback and recovery playbook",
            "Clawback",
        ),
        (
            "DOC_058",
            "public_internal",
            "biometric step-up authentication trigger rules",
            "Biometric Step-Up",
        ),
        (
            "DOC_059",
            "fraud_investigator",
            "sim-swap and phone port-out fraud escalation",
            "Sim-Swap",
        ),
    ]

    for doc_id, role, query, phrase in scenario_specs:
        questions.append(
            {
                "question_id": f"Q_{len(questions) + 1:03d}",
                "query": query,
                "role": role,
                "gold_doc_ids": [doc_id],
                "gold_phrase": phrase,
                "category": "scenario_lookup",
            }
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for item in questions:
                f.write(json.dumps(item) + "\n")
    return questions


def resolve_gold_chunk_ids(
    question: dict[str, Any],
    chunks: list[DocumentChunk],
) -> set[str]:
    """Resolve gold chunk IDs for a question given a specific chunking strategy's chunks."""
    gold_docs = set(question["gold_doc_ids"])
    phrase = str(question.get("gold_phrase", "")).lower()
    matched = {
        c.chunk_id
        for c in chunks
        if c.doc_id in gold_docs and (not phrase or phrase in c.text.lower())
    }
    if not matched:
        matched = {c.chunk_id for c in chunks if c.doc_id in gold_docs}
    return matched
