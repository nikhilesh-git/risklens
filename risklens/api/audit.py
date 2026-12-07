"""API request audit logging to SQL (api_audit_log) and structured logs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, text

from risklens.guardrails.events import SecurityEvent
from risklens.logging_utils import get_logger

logger = get_logger("risklens.api")


def record_audit_event(
    engine: Engine | None,
    request_id: str,
    endpoint: str,
    caller_role: str,
    query_summary: str,
    returned_doc_ids: list[str],
    latency_ms: float,
    status_code: int = 200,
) -> None:
    """Persist API traceability record into api_audit_log and emit structured log."""
    now_iso = datetime.now(UTC).isoformat()
    doc_ids_json = json.dumps(returned_doc_ids)

    logger.info(
        "API request processed",
        extra={
            "extra_fields": {
                "request_id": request_id,
                "endpoint": endpoint,
                "caller_role": caller_role,
                "returned_doc_count": len(returned_doc_ids),
                "latency_ms": round(latency_ms, 3),
                "status_code": status_code,
            }
        },
    )

    if engine is None:
        return

    stmt = text("""
        INSERT INTO api_audit_log (
            request_id, endpoint, caller_role, query_summary,
            returned_doc_ids, latency_ms, status_code, created_at
        ) VALUES (
            :request_id, :endpoint, :caller_role, :query_summary,
            :returned_doc_ids, :latency_ms, :status_code, :created_at
        )
        """)
    with engine.begin() as conn:
        conn.execute(
            stmt,
            {
                "request_id": request_id,
                "endpoint": endpoint,
                "caller_role": caller_role,
                "query_summary": query_summary[:400],
                "returned_doc_ids": doc_ids_json,
                "latency_ms": round(latency_ms, 3),
                "status_code": status_code,
                "created_at": now_iso,
            },
        )


def record_security_event(engine: Engine | None, event: SecurityEvent) -> None:
    """Persist a security event (signal names, counts, fingerprints only; never raw prompts)."""
    if engine is None:
        return
    stmt = text("""
        INSERT INTO security_events (
            request_id, event_type, severity, stage, caller_role, user_id_masked, details, created_at
        ) VALUES (
            :request_id, :event_type, :severity, :stage, :caller_role, :user_id_masked, :details,
            :created_at
        )
        """)
    with engine.begin() as conn:
        conn.execute(
            stmt,
            {
                "request_id": event.request_id,
                "event_type": event.event_type,
                "severity": event.severity,
                "stage": event.stage,
                "caller_role": event.role,
                "user_id_masked": event.user_id_masked,
                "details": json.dumps(event.details, default=str)[:2000],
                "created_at": event.created_at,
            },
        )


def record_ask(engine: Engine | None, row: dict[str, Any]) -> None:
    """Persist one /ask outcome. ``query_masked`` must already be masked by the caller."""
    if engine is None:
        return
    stmt = text("""
        INSERT INTO rag_ask_log (
            request_id, correlation_id, user_id_masked, caller_role, conversation_id,
            query_fingerprint, query_masked, status, abstain_reason, cited_chunk_ids,
            llm_provider, fallback_used, guardrails, latency_ms, created_at
        ) VALUES (
            :request_id, :correlation_id, :user_id_masked, :caller_role, :conversation_id,
            :query_fingerprint, :query_masked, :status, :abstain_reason, :cited_chunk_ids,
            :llm_provider, :fallback_used, :guardrails, :latency_ms, :created_at
        )
        """)
    with engine.begin() as conn:
        conn.execute(stmt, {"created_at": datetime.now(UTC).isoformat(), **row})


def record_eval_run(engine: Engine | None, row: dict[str, Any]) -> None:
    if engine is None:
        return
    stmt = text("""
        INSERT INTO rag_eval_runs (
            job_id, status, gate_passed, config_fingerprint, summary, started_at, finished_at
        ) VALUES (
            :job_id, :status, :gate_passed, :config_fingerprint, :summary, :started_at, :finished_at
        )
        """)
    with engine.begin() as conn:
        conn.execute(stmt, row)
