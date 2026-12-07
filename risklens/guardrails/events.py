"""Security event records. Events carry signal names, counts, and fingerprints, never raw text."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from risklens.logging_utils import get_logger

logger = get_logger("risklens.security")


@dataclass
class SecurityEvent:
    event_type: str
    severity: str  # info | warning | critical
    stage: str  # input | retrieval | context | generation | output | auth
    role: str | None = None
    user_id_masked: str | None = None
    request_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


SecuritySink = Callable[[SecurityEvent], None]


def log_security_event(event: SecurityEvent) -> None:
    logger.warning(
        "security_event",
        extra={
            "extra_fields": {
                "event_type": event.event_type,
                "severity": event.severity,
                "stage": event.stage,
                "role": event.role,
                "user": event.user_id_masked,
                "request_id": event.request_id,
                **event.details,
            }
        },
    )
