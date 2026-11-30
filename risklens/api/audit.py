"""API request audit logging to SQL (api_audit_log) and structured logs."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import Engine, text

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
    now_iso = datetime.now(timezone.utc).isoformat()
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

    stmt = text(
        """
        INSERT INTO api_audit_log (
            request_id, endpoint, caller_role, query_summary,
            returned_doc_ids, latency_ms, status_code, created_at
        ) VALUES (
            :request_id, :endpoint, :caller_role, :query_summary,
            :returned_doc_ids, :latency_ms, :status_code, :created_at
        )
        """
    )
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
