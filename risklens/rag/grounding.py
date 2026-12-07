"""Structured LLM output parsing, citation verification, and claim-level groundedness checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from risklens.rag.text_utils import content_terms, extract_numbers, split_sentences

_CHUNK_ID = re.compile(r"\[?\b(DOC_\d{3}__[a-z]+_\d+)\b\]?")


class LLMClaim(BaseModel):
    model_config = ConfigDict(extra="ignore")
    statement: str = Field(..., min_length=1, max_length=2000)
    citations: list[str] = Field(default_factory=list, max_length=10)


class LLMAnswerPayload(BaseModel):
    """Schema every generator must emit. Validated before anything reaches the user."""

    model_config = ConfigDict(extra="ignore")
    answer: str = Field(default="", max_length=6000)
    claims: list[LLMClaim] = Field(default_factory=list, max_length=20)
    abstain: bool = False
    abstain_reason: str | None = Field(default=None, max_length=300)


@dataclass
class ParseResult:
    payload: LLMAnswerPayload | None
    error: str | None = None
    salvaged: bool = False


def _extract_json_object(text: str) -> str | None:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I | re.M)
    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return cleaned[start : i + 1]
    return None


def parse_llm_output(text: str) -> ParseResult:
    """Parse/validate model output. Malformed output never raises; it returns an error code."""
    if not text or not text.strip():
        return ParseResult(None, "empty_output")
    raw = _extract_json_object(text)
    if raw is not None:
        try:
            return ParseResult(LLMAnswerPayload.model_validate(json.loads(raw)))
        except (json.JSONDecodeError, ValidationError):
            pass
    # Salvage plain-text answers that still carry inline [chunk_id] citations.
    claims: list[LLMClaim] = []
    for sent in split_sentences(text):
        cites = _CHUNK_ID.findall(sent)
        stmt = _CHUNK_ID.sub("", sent).strip(" -*")
        if cites and stmt:
            claims.append(LLMClaim(statement=stmt, citations=cites))
    if claims:
        return ParseResult(LLMAnswerPayload(answer="", claims=claims), salvaged=True)
    return ParseResult(None, "malformed_output")


@dataclass
class ClaimVerdict:
    statement: str
    citations: list[str]
    valid_citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    support_score: float = 0.0
    unsupported_numbers: list[str] = field(default_factory=list)
    supported: bool = False
    failure_reason: str | None = None


def verify_claims(
    claims: list[LLMClaim],
    context_by_id: dict[str, str],
    min_support: float = 0.6,
) -> list[ClaimVerdict]:
    """Check each claim against the passages it cites.

    A claim is supported only if (a) it cites at least one chunk that was actually in the
    authorized context, (b) at least ``min_support`` of its content terms occur in the cited
    text, and (c) every number in the claim occurs in the cited text. (c) matters most for
    finance: an altered threshold ("DTI below 45%" vs "39%") is a hallucination even if all
    other words match.
    """
    verdicts: list[ClaimVerdict] = []
    for claim in claims:
        v = ClaimVerdict(statement=claim.statement.strip(), citations=list(claim.citations))
        for cid in claim.citations:
            norm = cid.strip().strip("[]")
            (v.valid_citations if norm in context_by_id else v.invalid_citations).append(norm)
        if not v.citations:
            v.failure_reason = "uncited_claim"
        elif not v.valid_citations:
            v.failure_reason = "invalid_citation"
        else:
            cited_text = "\n".join(context_by_id[c] for c in v.valid_citations)
            c_terms = content_terms(v.statement, drop_generic=False)
            t_terms = content_terms(cited_text, drop_generic=False)
            v.support_score = round(len(c_terms & t_terms) / len(c_terms), 4) if c_terms else 0.0
            v.unsupported_numbers = sorted(
                extract_numbers(v.statement) - extract_numbers(cited_text)
            )
            if v.unsupported_numbers:
                v.failure_reason = "unsupported_number"
            elif v.support_score < min_support:
                v.failure_reason = "low_support"
            else:
                v.supported = True
        verdicts.append(v)
    return verdicts
