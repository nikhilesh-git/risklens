"""API authentication (API keys from environment) and role authorization.

Two modes:

* ``api_key`` - enabled when ``RISKLENS_API_KEYS`` is set to a JSON object mapping each key to
  ``{"user_id": "...", "roles": ["..."]}``. Requests must send ``X-API-Key``; the requested
  role must be one the key holds and the asserted ``user_id`` must match the key's user.
* ``dev_header`` - when no keys are configured. Identity and role are taken from the request
  (as in the original API). For local development and tests only; reported by ``/health``.

Keys are compared in constant time and are never logged.
"""

from __future__ import annotations

import hmac
import json
from dataclasses import dataclass, field

from risklens.config import get_settings
from risklens.guardrails.rbac import is_known_role


@dataclass(frozen=True)
class Principal:
    user_id: str | None
    roles: frozenset[str] = field(default_factory=frozenset)
    auth_mode: str = "dev_header"


class AuthError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class Authenticator:
    def __init__(self, api_keys_json: str | None = None) -> None:
        raw = api_keys_json if api_keys_json is not None else get_settings().api_keys_json
        self._keys: dict[str, Principal] = {}
        if raw and raw.strip():
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("RISKLENS_API_KEYS must be a JSON object") from exc
            for key, info in parsed.items():
                roles = frozenset(r for r in info.get("roles", []) if is_known_role(r))
                self._keys[str(key)] = Principal(str(info.get("user_id", "")), roles, "api_key")

    @property
    def mode(self) -> str:
        return "api_key" if self._keys else "dev_header"

    def authenticate(self, api_key: str | None) -> Principal:
        if not self._keys:
            return Principal(user_id=None, roles=frozenset(), auth_mode="dev_header")
        if not api_key:
            raise AuthError(401, "missing_api_key", "Authentication required (X-API-Key).")
        for key, principal in self._keys.items():
            if hmac.compare_digest(key.encode("utf-8"), api_key.encode("utf-8")):
                return principal
        raise AuthError(401, "invalid_api_key", "Invalid API key.")

    @staticmethod
    def authorize(principal: Principal, role: str | None, user_id: str | None = None) -> str:
        """Return the effective role or raise. Missing/unknown roles are always denied."""
        if not is_known_role(role):
            raise AuthError(403, "invalid_role", "A valid role is required.")
        assert role is not None
        if principal.auth_mode == "api_key":
            if role not in principal.roles:
                raise AuthError(403, "role_not_granted", "The requested role is not granted.")
            if user_id and principal.user_id and user_id != principal.user_id:
                raise AuthError(403, "identity_mismatch", "user_id does not match credentials.")
        return role
