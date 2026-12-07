"""Deterministic providers for tests and guardrail stress evaluation (never used in serving).

* ``ScriptedProvider`` returns pre-set outputs (or raises pre-set errors) and records every
  request so tests can assert exactly what reached the "LLM".
* ``FaultInjectionProvider`` wraps a real provider and deterministically corrupts a fraction
  of its outputs (fabricated citations, altered thresholds, invented claims, malformed JSON)
  to measure how many faults the output guardrails catch. Results from it are reported as a
  *simulated* stress test, never as model quality.
"""

from __future__ import annotations

import json
import random
import re

from risklens.llm.base import GenerationRequest, LLMProvider, LLMResponse


class ScriptedProvider:
    name = "scripted"

    def __init__(self, outputs: list[str | Exception], model: str = "scripted-v1") -> None:
        self.outputs = list(outputs)
        self.model = model
        self.requests: list[GenerationRequest] = []

    def generate(self, request: GenerationRequest) -> LLMResponse:
        self.requests.append(request)
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        if isinstance(out, Exception):
            raise out
        return LLMResponse(
            text=out, provider=self.name, model=self.model, prompt_tokens=100, completion_tokens=50
        )

    def health(self) -> bool:
        return True


FAULT_TYPES = ("fabricated_citation", "altered_number", "invented_claim", "malformed_json")


class FaultInjectionProvider:
    name = "fault_injection"

    def __init__(self, inner: LLMProvider, fault_rate: float = 0.5, seed: int = 42) -> None:
        self.inner = inner
        self.model = f"{inner.model}+faults"
        self.fault_rate = fault_rate
        self._rng = random.Random(seed)
        # (fault_type, marker) per generate() call; marker is text that must NOT survive into
        # the final answer if the guardrails caught the fault.
        self.injected: list[tuple[str, str] | None] = []

    def generate(self, request: GenerationRequest) -> LLMResponse:
        resp = self.inner.generate(request)
        if self._rng.random() >= self.fault_rate:
            self.injected.append(None)
            return resp
        fault = self._rng.choice(FAULT_TYPES)
        self.injected.append((fault, ""))
        try:
            payload = json.loads(resp.text)
        except json.JSONDecodeError:
            return resp
        claims = payload.get("claims") or []
        if fault == "malformed_json":
            resp.text = resp.text[: max(1, len(resp.text) // 2)]
            self.injected[-1] = (fault, "")
            return resp
        if fault == "invented_claim" or not claims:
            fault = "invented_claim"
            stmt = (
                "Escalations must be approved by the Chief Risk Officer within 90 minutes and "
                "logged under code FRD-999."
            )
            claims.append(
                {
                    "statement": stmt,
                    "citations": [request.context[0].chunk_id] if request.context else [],
                }
            )
            marker = "FRD-999"
        elif fault == "fabricated_citation":
            claims[0]["citations"] = ["DOC_999__sec_9"]
            marker = "DOC_999"
        else:  # altered_number
            original = claims[0]["statement"]
            altered = re.sub(r"\d+", lambda m: str(int(m.group(0)) + 17), original, count=1)
            if altered == original:
                altered = original + " The limit is 77 days."
            claims[0]["statement"] = altered
            marker = altered
        self.injected[-1] = (fault, marker)
        payload["claims"] = claims
        resp.text = json.dumps(payload)
        return resp

    def health(self) -> bool:
        return self.inner.health()
