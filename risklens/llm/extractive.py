"""Deterministic extractive generator: a no-LLM, fully grounded baseline and fallback.

It selects the context sentences that best cover the question (IDF-weighted term
coverage) and emits them as cited claims in the same JSON schema an LLM must produce.
It never writes text that is not in the authorized context, so it cannot invent policy.
It is also the CI baseline that answer-quality metrics are compared against.
"""

from __future__ import annotations

import json
import re
import time

from risklens.llm.base import GenerationRequest, LLMResponse
from risklens.rag.text_utils import IdfTable, content_terms, split_sentences


class ExtractiveProvider:
    name = "extractive"
    model = "extractive-idf-v1"

    def __init__(
        self,
        idf: IdfTable | None = None,
        min_sentence_coverage: float = 0.3,
        max_claims: int = 4,
        max_claims_per_chunk: int = 2,
    ) -> None:
        self.idf = idf
        self.min_sentence_coverage = min_sentence_coverage
        self.max_claims = max_claims
        self.max_claims_per_chunk = max_claims_per_chunk

    def generate(self, request: GenerationRequest) -> LLMResponse:
        t0 = time.perf_counter()
        idf = self.idf or IdfTable(p.text for p in request.context)
        q_terms = content_terms(request.question) - request.exclude_terms
        if not q_terms:
            q_terms = content_terms(request.question)
        candidates: list[tuple[float, int, int, str, str]] = []
        for c_idx, passage in enumerate(request.context):
            title_terms = content_terms(passage.title)
            for s_idx, sent in enumerate(split_sentences(passage.text)):
                # Synonym-aware IDF coverage; matches that only echo the document title count
                # half, so "This SOP defines rules for <title>" does not outrank substance.
                cov = idf.weighted_coverage(
                    q_terms, content_terms(sent), request.term_synonyms, title_terms
                )
                if cov >= self.min_sentence_coverage:
                    candidates.append((cov, c_idx, s_idx, passage.chunk_id, sent))

        # Highest coverage first; ties keep retrieval order then sentence order.
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
        chosen: list[tuple[int, int, str, str]] = []
        per_chunk: dict[str, int] = {}
        seen: set[str] = set()
        titles = [p.title for p in request.context if p.title]
        for _cov, c_idx, s_idx, cid, sent in candidates:
            if len(chosen) >= self.max_claims:
                break
            # Template skeleton: numbers, codes, and SOP titles removed. Two documents stating
            # the same rule with different numbers must not be merged into one answer; the
            # higher-ranked document's version wins.
            skeleton = sent
            for t in titles:
                skeleton = skeleton.replace(t, "<title>")
            skeleton = re.sub(r"[A-Z]+-\d+|\d+(?:\.\d+)?", "#", skeleton)
            if request.compare_documents:
                skeleton = f"{cid.split('__')[0]}::{skeleton}"
            if per_chunk.get(cid, 0) >= self.max_claims_per_chunk or skeleton in seen:
                continue
            per_chunk[cid] = per_chunk.get(cid, 0) + 1
            seen.add(skeleton)
            chosen.append((c_idx, s_idx, cid, sent))
        # Present in document order for readability.
        chosen.sort(key=lambda c: (c[0], c[1]))

        payload: dict[str, object]
        if not chosen:
            payload = {
                "answer": "",
                "claims": [],
                "abstain": True,
                "abstain_reason": "no_context_sentence_addresses_question",
            }
        else:
            claims = [{"statement": sent, "citations": [cid]} for _, _, cid, sent in chosen]
            payload = {
                "answer": " ".join(sent for _, _, _, sent in chosen),
                "claims": claims,
                "abstain": False,
                "abstain_reason": None,
            }
        return LLMResponse(
            text=json.dumps(payload),
            provider=self.name,
            model=self.model,
            prompt_tokens=None,
            completion_tokens=None,
            latency_s=time.perf_counter() - t0,
        )

    def health(self) -> bool:
        return True
