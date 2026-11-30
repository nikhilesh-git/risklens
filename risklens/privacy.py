"""Privacy controls for hashing and masking identifiers."""

from __future__ import annotations

import hashlib
import hmac


def hash_identifier(value: str, salt: str = "risklens-dev-salt", length: int = 16) -> str:
    """Deterministically hash an identifier using HMAC-SHA256 without storing raw PII."""
    digest = hmac.new(
        salt.encode("utf-8"),
        str(value).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return digest[:length]


def mask_identifier(value: str, visible_prefix: int = 4, visible_suffix: int = 2) -> str:
    """Mask an identifier for logs and API audit trails."""
    s = str(value)
    if len(s) <= visible_prefix + visible_suffix:
        return "*" * len(s)
    masked_len = len(s) - visible_prefix - visible_suffix
    return f"{s[:visible_prefix]}{'*' * masked_len}{s[-visible_suffix:]}"
