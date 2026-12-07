"""Configurable sensitive-identifier detection and masking for inputs, outputs, and logs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from risklens.privacy import mask_identifier

DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "sensitive_data.yaml"


def _luhn_valid(raw: str) -> bool:
    digits = [int(c) for c in raw if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    for idx, digit in enumerate(reversed(digits)):
        if idx % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


_VALIDATORS = {"luhn": _luhn_valid}


@dataclass(frozen=True)
class MaskingRule:
    name: str
    pattern: re.Pattern[str]
    strategy: str
    validator: str | None = None


@dataclass
class MaskingResult:
    """Masked text plus a count of each sensitive identifier type found (never the raw values)."""

    text: str
    findings: dict[str, int] = field(default_factory=dict)

    @property
    def found_sensitive(self) -> bool:
        return bool(self.findings)


class SensitiveDataMasker:
    """Detect and mask configured sensitive identifiers. Rules are loaded from YAML."""

    def __init__(self, rules_path: Path | None = None, rules: list[dict[str, Any]] | None = None):
        if rules is None:
            cfg = yaml.safe_load((rules_path or DEFAULT_RULES_PATH).read_text(encoding="utf-8"))
            rules = cfg.get("rules", [])
        self.rules: list[MaskingRule] = []
        for r in rules:
            strategy = str(r.get("strategy", "redact"))
            if strategy not in {"partial", "redact"}:
                raise ValueError(f"Unsupported masking strategy: {strategy}")
            validator = r.get("validator")
            if validator is not None and validator not in _VALIDATORS:
                raise ValueError(f"Unsupported masking validator: {validator}")
            self.rules.append(
                MaskingRule(
                    name=str(r["name"]),
                    pattern=re.compile(str(r["pattern"])),
                    strategy=strategy,
                    validator=validator,
                )
            )

    def mask(self, text: str) -> MaskingResult:
        """Return text with all configured identifiers masked and per-type counts."""
        findings: dict[str, int] = {}
        out = str(text)
        for rule in self.rules:

            def _sub(m: re.Match[str], rule: MaskingRule = rule) -> str:
                raw = m.group(0)
                if rule.validator and not _VALIDATORS[rule.validator](raw):
                    return raw
                findings[rule.name] = findings.get(rule.name, 0) + 1
                if rule.strategy == "partial":
                    return mask_identifier(raw, visible_prefix=5, visible_suffix=2)
                return f"[REDACTED_{rule.name.upper()}]"

            out = rule.pattern.sub(_sub, out)
        return MaskingResult(text=out, findings=findings)

    def detect(self, text: str) -> dict[str, int]:
        """Count sensitive identifiers without returning their values."""
        return self.mask(text).findings


def fingerprint(text: str) -> str:
    """Stable non-reversible fingerprint for correlating identical prompts in audit logs."""
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()[:16]


def safe_log_summary(text: str, masker: SensitiveDataMasker, max_chars: int = 200) -> str:
    """Masked + truncated text suitable for audit logs (never the raw prompt)."""
    masked = masker.mask(text).text
    return masked if len(masked) <= max_chars else masked[: max_chars - 3] + "..."
