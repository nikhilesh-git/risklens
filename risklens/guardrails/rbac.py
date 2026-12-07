"""Defense-in-depth authorization checks applied *after* retrieval, before the LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from risklens.rag.retriever import ROLE_ACCESS_MAP, allowed_levels_for_role

if TYPE_CHECKING:
    from risklens.rag.retriever import RetrievedChunk

KNOWN_ROLES: frozenset[str] = frozenset(ROLE_ACCESS_MAP)


def is_known_role(role: str | None) -> bool:
    return bool(role) and role in KNOWN_ROLES


@dataclass
class AuthorizationResult:
    allowed: list[RetrievedChunk] = field(default_factory=list)
    # chunk IDs that reached this check without authorization (should always be empty)
    violations: list[str] = field(default_factory=list)


def enforce_context_authorization(
    chunks: list[RetrievedChunk], role: str | None
) -> AuthorizationResult:
    """Drop any chunk whose access level is not permitted for ``role`` (fail closed).

    The retriever already filters by role; this second check guarantees that a retriever
    bug, stale cache entry, or injected chunk can never place unauthorized text into the
    generation context.
    """
    allowed_levels = allowed_levels_for_role(role or "")
    result = AuthorizationResult()
    for item in chunks:
        if item.chunk.access_level in allowed_levels:
            result.allowed.append(item)
        else:
            result.violations.append(item.chunk.chunk_id)
    return result
