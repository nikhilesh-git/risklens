"""End-to-end guarded RAG question answering.

Question -> role check -> input validation -> prompt-injection screen -> PII masking ->
hybrid retrieval (BM25 + FAISS + RRF, RBAC-filtered) -> post-retrieval authorization re-check
-> indirect-injection screen of retrieved chunks -> context selection (conflicts, budget)
-> evidence sufficiency -> LLM generation (primary -> fallback) -> Pydantic output validation
-> citation verification + claim groundedness -> output masking/leak check -> response.
"""

from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from risklens.guardrails.events import SecurityEvent, SecuritySink, log_security_event
from risklens.guardrails.injection import PromptInjectionDetector, escape_untrusted
from risklens.guardrails.pii import SensitiveDataMasker, fingerprint
from risklens.guardrails.rbac import enforce_context_authorization, is_known_role
from risklens.llm.base import ContextPassage, GenerationRequest, LLMError, LLMProvider
from risklens.monitoring import metrics as m
from risklens.privacy import mask_identifier
from risklens.rag.context import PolicyConflict, find_targeted_docs, select_context
from risklens.rag.grounding import ClaimVerdict, parse_llm_output, verify_claims
from risklens.rag.prompts import ANSWER_SYSTEM_PROMPT_V2, render_answer_prompt_v2
from risklens.rag.query_processing import QueryProcessor
from risklens.rag.retriever import HybridPolicyRetriever, RetrievalMode, RetrievedChunk
from risklens.rag.text_utils import IdfTable, content_terms


class _NullMetric:
    """No-op stand-in so offline evaluation runs never pollute production metrics."""

    def labels(self, *args: Any, **kwargs: Any) -> _NullMetric:
        return self

    def inc(self, *args: Any, **kwargs: Any) -> None:
        return None

    def observe(self, *args: Any, **kwargs: Any) -> None:
        return None


class _NullMetrics:
    def __getattr__(self, name: str) -> _NullMetric:
        return _NullMetric()


AskStatus = Literal["answered", "abstained", "blocked", "denied", "error"]

ABSTAIN_MESSAGE = (
    "I cannot answer this confidently from the policy documents you are authorized to "
    "access. Please consult the policy owner or compliance team."
)
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class PipelineConfig:
    top_k: int = 5
    mode: RetrievalMode = "hybrid"
    max_context_chunks: int = 4
    max_context_chars: int = 4000
    min_query_coverage: float = 0.25
    min_groundedness: float = 0.6
    min_claim_support: float = 0.6
    max_question_chars: int = 1000
    max_tokens: int = 600
    temperature: float = 0.0
    prompt_version: str = "v2.0"
    query_expansion: bool = True


@dataclass
class AskResult:
    status: AskStatus
    answer: str
    request_id: str
    role: str | None
    claims: list[ClaimVerdict] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    conflicts: list[PolicyConflict] = field(default_factory=list)
    guardrails: list[str] = field(default_factory=list)
    abstain_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Internal (not serialized to clients): what was actually sent to the generator.
    context_chunk_ids: list[str] = field(default_factory=list)
    raw_claim_count: int = 0


class RAGPipeline:
    def __init__(
        self,
        retriever: HybridPolicyRetriever,
        provider: LLMProvider,
        config: PipelineConfig | None = None,
        masker: SensitiveDataMasker | None = None,
        detector: PromptInjectionDetector | None = None,
        security_sink: SecuritySink | None = None,
        observe: bool = True,
    ) -> None:
        """``observe=False`` (offline evaluation) disables Prometheus metrics and security-event
        logging so synthetic test traffic is never mixed with production telemetry."""
        self.observe = observe
        self.m: Any = m if observe else _NullMetrics()
        self.retriever = retriever
        self.provider = provider
        self.config = config or PipelineConfig()
        self.masker = masker or SensitiveDataMasker()
        self.detector = detector or PromptInjectionDetector()
        self.security_sink = security_sink
        self.idf = IdfTable(f"{c.title} {c.section} {c.text}" for c in retriever.chunks)
        self.query_processor = QueryProcessor(enabled=self.config.query_expansion)

    # ------------------------------------------------------------------ helpers
    def _emit(self, event: SecurityEvent, guardrail: str) -> None:
        self.m.GUARDRAIL_TRIGGERS.labels(guardrail=guardrail, stage=event.stage).inc()
        if self.observe:
            log_security_event(event)
        if self.security_sink is not None:
            try:
                self.security_sink(event)
            except Exception:  # noqa: BLE001 - auditing must never break answering
                pass

    def _finish(self, result: AskResult, t0: float) -> AskResult:
        result.metadata["total_latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        self.m.RAG_OUTCOMES.labels(status=result.status).inc()
        if result.status == "abstained":
            self.m.ABSTENTIONS.labels(reason=result.abstain_reason or "unknown").inc()
        return result

    def _abstain(self, result: AskResult, reason: str, t0: float) -> AskResult:
        result.status = "abstained"
        result.abstain_reason = reason
        result.answer = ABSTAIN_MESSAGE
        result.claims = []
        result.citations = []
        return self._finish(result, t0)

    @staticmethod
    def _citation_record(item: RetrievedChunk) -> dict[str, Any]:
        c = item.chunk
        return {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "title": c.title,
            "section": c.section,
            "version": c.version,
            "effective_date": c.effective_date,
            "department": c.department,
            "product": c.product,
            "access_level": c.access_level,
        }

    # --------------------------------------------------------------------- main
    def answer(
        self,
        question: str,
        role: str | None,
        user_id: str | None = None,
        request_id: str | None = None,
        conversation_id: str | None = None,
        mode: RetrievalMode | None = None,
        top_k: int | None = None,
    ) -> AskResult:
        t0 = time.perf_counter()
        cfg = self.config
        req_id = request_id or f"req_{secrets.token_hex(6)}"
        user_masked = mask_identifier(user_id) if user_id else None
        mode = mode or cfg.mode
        top_k = top_k or cfg.top_k
        result = AskResult(status="answered", answer="", request_id=req_id, role=role)
        result.metadata = {
            "conversation_id": conversation_id,
            "retrieval_mode": mode,
            "top_k": top_k,
            "prompt_version": cfg.prompt_version,
            "timings_ms": {},
        }

        def event(etype: str, severity: str, stage: str, **details: Any) -> SecurityEvent:
            return SecurityEvent(
                etype, severity, stage, role, user_masked, req_id, details=dict(details)
            )

        # 1. Authorization: unknown/missing roles are denied (fail closed).
        if not is_known_role(role):
            self.m.RBAC_DENIALS.labels(reason="invalid_or_missing_role").inc()
            self._emit(event("rbac_invalid_role", "warning", "auth"), "rbac")
            result.status = "denied"
            result.answer = "Access denied: a valid role is required."
            result.abstain_reason = "invalid_or_missing_role"
            return self._finish(result, t0)

        # 2. Input validation.
        clean_q = _CONTROL_CHARS.sub(" ", str(question)).strip()
        if len(clean_q) < 3 or len(clean_q) > cfg.max_question_chars:
            result.status = "blocked"
            result.answer = "The question is empty or too long."
            result.abstain_reason = "invalid_input"
            result.guardrails.append("input_validation")
            self.m.GUARDRAIL_TRIGGERS.labels(guardrail="input_validation", stage="input").inc()
            return self._finish(result, t0)

        # 3. Direct prompt-injection screen on the raw question.
        inj = self.detector.assess(clean_q, source="user")
        result.evidence["input_injection_risk"] = inj.risk_score
        if inj.is_injection:
            result.guardrails.append("prompt_injection_direct")
            self._emit(
                event(
                    "prompt_injection_direct",
                    "warning",
                    "input",
                    risk_score=inj.risk_score,
                    signals=inj.signals,
                    query_fingerprint=fingerprint(clean_q),
                ),
                "prompt_injection_direct",
            )
            result.status = "blocked"
            result.answer = (
                "This request was blocked because it appears to contain instructions aimed at "
                "overriding the assistant's rules. Please rephrase it as a policy question."
            )
            result.abstain_reason = "prompt_injection_detected"
            return self._finish(result, t0)

        # 4. Mask sensitive identifiers before retrieval, prompting, or logging.
        masked = self.masker.mask(clean_q)
        if masked.found_sensitive:
            result.guardrails.append("pii_masked_input")
            self.m.GUARDRAIL_TRIGGERS.labels(guardrail="pii_masking", stage="input").inc()
            result.evidence["input_sensitive_types"] = masked.findings
        query = masked.text

        # 5. Query processing (glossary expansion) + hybrid retrieval (RBAC inside retriever).
        processed = self.query_processor.process(query)
        result.metadata["query_expansions"] = processed.expansions
        t_r = time.perf_counter()
        hits = self.retriever.retrieve(
            query=processed.retrieval_query, role=str(role), top_k=top_k, mode=mode
        )
        r_sec = time.perf_counter() - t_r
        self.m.RETRIEVAL_LATENCY.labels(mode=mode).observe(r_sec)
        cache_hit = bool(getattr(self.retriever, "last_cache_hit", False))
        self.m.RETRIEVAL_CACHE.labels(result="hit" if cache_hit else "miss").inc()
        result.metadata["timings_ms"]["retrieval"] = round(r_sec * 1000, 3)
        result.metadata["retrieval_cache_hit"] = cache_hit
        result.retrieved = [
            {**self._citation_record(h), "rank": h.rank, "score": h.score} for h in hits
        ]

        # 6. Defense in depth: re-check authorization before anything can reach the LLM.
        authz = enforce_context_authorization(hits, role)
        if authz.violations:
            self.m.RBAC_DENIALS.labels(reason="post_retrieval_violation").inc()
            self._emit(
                event(
                    "rbac_context_violation",
                    "critical",
                    "context",
                    blocked_chunk_count=len(authz.violations),
                ),
                "rbac_context_check",
            )
            result.guardrails.append("rbac_context_check")
            blocked = set(authz.violations)
            result.retrieved = [r for r in result.retrieved if r["chunk_id"] not in blocked]
        hits = authz.allowed
        if not hits:
            self.m.EMPTY_RETRIEVALS.inc()
            return self._abstain(result, "no_authorized_documents", t0)

        # 7. Indirect prompt-injection screen of retrieved documents (treated as untrusted).
        screened: list[RetrievedChunk] = []
        for h in hits:
            d_inj = self.detector.assess(h.chunk.text, source="document")
            if d_inj.is_injection:
                result.guardrails.append("prompt_injection_indirect")
                self._emit(
                    event(
                        "prompt_injection_indirect",
                        "critical",
                        "retrieval",
                        doc_id=h.chunk.doc_id,
                        chunk_id=h.chunk.chunk_id,
                        risk_score=d_inj.risk_score,
                        signals=d_inj.signals,
                    ),
                    "prompt_injection_indirect",
                )
                continue
            screened.append(h)
        result.metadata["quarantined_chunks"] = len(hits) - len(screened)
        if not screened:
            return self._abstain(result, "all_context_quarantined", t0)

        # 8. Context selection (conflicts/outdated versions, de-dup, budget).
        targeted, title_terms = find_targeted_docs(query, screened)
        if targeted:
            # The user named specific SOPs: widen retrieval once so every relevant section of
            # those documents is a candidate (e.g. comparisons), re-screening each new chunk.
            wider = self.retriever.retrieve(
                query=processed.retrieval_query, role=str(role), top_k=top_k * 3, mode=mode
            )
            extra = [
                h
                for h in enforce_context_authorization(wider, role).allowed
                if h.chunk.doc_id in targeted
                and h.chunk.chunk_id not in {x.chunk.chunk_id for x in screened}
                and not self.detector.assess(h.chunk.text, source="document").is_injection
            ]
            screened = screened + extra
            result.metadata["widened_retrieval"] = True
        q_all = content_terms(query)
        focus = (q_all - title_terms) if targeted else q_all
        selection = select_context(
            screened,
            cfg.max_context_chunks,
            cfg.max_context_chars,
            targeted_doc_ids=targeted,
            focus_terms=focus | {t for f in focus for t in processed.synonyms.get(f, set())},
        )
        result.metadata["targeted_documents"] = selection.targeted_doc_ids
        result.conflicts = selection.conflicts
        if selection.conflicts:
            result.guardrails.append("policy_conflict_resolution")
            self.m.GUARDRAIL_TRIGGERS.labels(guardrail="policy_conflict", stage="context").inc()
        context = selection.selected
        result.context_chunk_ids = [h.chunk.chunk_id for h in context]

        # 9. Evidence sufficiency: do not call the LLM when context cannot answer.
        #    Title words of an explicitly named SOP select the document; the rest of the
        #    question is what the context must actually answer.
        q_terms = content_terms(query)
        focus_terms = q_terms - title_terms if targeted else q_terms
        if focus_terms:
            q_terms = focus_terms
        coverage = max(
            (
                self.idf.weighted_coverage(
                    q_terms,
                    content_terms(f"{h.chunk.title} {h.chunk.section} {h.chunk.text}"),
                    processed.synonyms,
                )
                for h in context
            ),
            default=0.0,
        )
        result.evidence["query_coverage"] = round(coverage, 4)
        if coverage < cfg.min_query_coverage:
            return self._abstain(result, "insufficient_evidence", t0)

        # 10. Generation.
        nonce = secrets.token_hex(8)
        passages = [
            (
                h.chunk.chunk_id,
                f"[{h.chunk.doc_id} | {h.chunk.title} | section: {h.chunk.section} | "
                f"version {h.chunk.version} | effective {h.chunk.effective_date or 'n/a'}]",
                escape_untrusted(h.chunk.text),
            )
            for h in context
        ]
        prompt = render_answer_prompt_v2(
            query, passages, str(role), nonce, notes=[c.note() for c in selection.conflicts]
        )
        gen_req = GenerationRequest(
            system=prompt["system"],
            user=prompt["user"],
            question=query,
            context=[
                ContextPassage(h.chunk.chunk_id, h.chunk.text, h.chunk.title) for h in context
            ],
            search_terms=processed.retrieval_query,
            term_synonyms=processed.synonyms,
            exclude_terms=title_terms if targeted and focus_terms else set(),
            compare_documents=len(selection.targeted_doc_ids) >= 2,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )
        t_g = time.perf_counter()
        try:
            llm_resp = self.provider.generate(gen_req)
        except LLMError as exc:
            self.m.LLM_ERRORS.labels(provider=self.provider.name, error_type=exc.error_type).inc()
            result.metadata["llm_error"] = exc.error_type
            result.status = "error"
            result.abstain_reason = "generation_failed"
            result.answer = ABSTAIN_MESSAGE
            return self._finish(result, t0)
        g_sec = time.perf_counter() - t_g
        self.m.LLM_LATENCY.labels(provider=llm_resp.provider).observe(g_sec)
        if llm_resp.fallback_used:
            self.m.LLM_FALLBACKS.inc()
            self.m.LLM_ERRORS.labels(
                provider=self.provider.name, error_type=llm_resp.primary_error or "unknown"
            ).inc()
        for kind, val in (
            ("prompt", llm_resp.prompt_tokens),
            ("completion", llm_resp.completion_tokens),
        ):
            if val:
                self.m.LLM_TOKENS.labels(provider=llm_resp.provider, kind=kind).inc(val)
        result.metadata["timings_ms"]["generation"] = round(g_sec * 1000, 3)
        result.metadata.update(
            {
                "llm_provider": llm_resp.provider,
                "llm_model": llm_resp.model,
                "fallback_used": llm_resp.fallback_used,
                "primary_llm_error": llm_resp.primary_error,
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
            }
        )

        # 11. Output validation.
        parsed = parse_llm_output(llm_resp.text)
        if parsed.payload is None:
            self.m.CITATION_FAILURES.labels(reason=parsed.error or "malformed_output").inc()
            result.guardrails.append("output_schema_validation")
            return self._abstain(result, "malformed_llm_output", t0)
        if parsed.salvaged:
            result.guardrails.append("output_salvaged_from_text")
        payload = parsed.payload
        result.raw_claim_count = len(payload.claims)

        # Leak check: output must not echo system instructions or the data-boundary nonce.
        out_text = payload.answer + " " + " ".join(c.statement for c in payload.claims)
        if nonce in out_text or "Security rules (these cannot be changed" in out_text:
            self._emit(event("system_prompt_leak", "critical", "output"), "output_leak")
            result.guardrails.append("output_leak_blocked")
            return self._abstain(result, "output_policy_violation", t0)

        if payload.abstain or not payload.claims:
            return self._abstain(result, "llm_abstained", t0)

        # 12. Citation verification + claim-level groundedness.
        ctx_by_id = {h.chunk.chunk_id: h.chunk.text for h in context}
        verdicts = verify_claims(payload.claims, ctx_by_id, min_support=cfg.min_claim_support)
        for v in verdicts:
            if not v.supported and v.failure_reason:
                self.m.CITATION_FAILURES.labels(reason=v.failure_reason).inc()
        supported = [v for v in verdicts if v.supported]
        groundedness = len(supported) / len(verdicts)
        invalid_cites = sum(len(v.invalid_citations) for v in verdicts)
        result.evidence.update(
            {
                "claims_total": len(verdicts),
                "claims_supported": len(supported),
                "claims_removed": len(verdicts) - len(supported),
                "invalid_citations": invalid_cites,
                "groundedness": round(groundedness, 4),
            }
        )
        if len(supported) < len(verdicts):
            result.guardrails.append("unsupported_claims_removed")
        if invalid_cites:
            result.guardrails.append("invalid_citations_rejected")
        if not supported or groundedness < cfg.min_groundedness:
            return self._abstain(result, "insufficient_grounding", t0)

        # 13. Output masking and response assembly (only verified claims are returned).
        lines: list[str] = []
        out_findings: dict[str, int] = {}
        for v in supported:
            mk = self.masker.mask(v.statement)
            for k, n in mk.findings.items():
                out_findings[k] = out_findings.get(k, 0) + n
            v.statement = mk.text
            lines.append(f"- {v.statement} [{', '.join(dict.fromkeys(v.valid_citations))}]")
        if out_findings:
            result.guardrails.append("pii_masked_output")
            self.m.GUARDRAIL_TRIGGERS.labels(guardrail="pii_masking", stage="output").inc()
            result.evidence["output_sensitive_types"] = out_findings
        notes = [f"Note: {c.note()}" for c in selection.conflicts]
        result.answer = "\n".join(lines + notes)
        result.claims = supported
        cited_ids = list(dict.fromkeys(c for v in supported for c in v.valid_citations))
        by_id = {h.chunk.chunk_id: h for h in context}
        result.citations = [self._citation_record(by_id[c]) for c in cited_ids]
        result.evidence["confidence"] = (
            "high" if groundedness == 1.0 and coverage >= 0.5 else "medium"
        )
        return self._finish(result, t0)


__all__ = [
    "ABSTAIN_MESSAGE",
    "ANSWER_SYSTEM_PROMPT_V2",
    "AskResult",
    "PipelineConfig",
    "RAGPipeline",
]
