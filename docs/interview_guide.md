# RiskLens — How to Explain the Architecture (Interview Guide)

## 30-second version

"RiskLens is a synthetic-data credit-risk and fraud platform. On top of the ML pipeline (validated data, point-in-time features, LightGBM with a leakage gate, graph-based fraud rings), I built a policy assistant that answers staff questions from internal SOPs. It uses hybrid retrieval (BM25 plus dense embeddings, fused with Reciprocal Rank Fusion), applies role-based access control *before* anything reaches the model, generates answers through a pluggable LLM layer (local Ollama by default), and then verifies every claim against the cited text — including every number — before returning it. If the evidence isn't there, it abstains. A labelled evaluation suite with quality gates runs in CI and fails the build on regressions or any access-control leak."

## The request path in seven steps

1. **Who are you?** API key → principal with granted roles. Asking for a role you don't hold is a 403 and a security event. Unknown or missing roles get nothing (fail closed).
2. **Is the input safe?** Pydantic validation, then a prompt-injection detector combining regex families, delimiter spoofing, obfuscation decoding, a small trained classifier, and AI-addressed imperatives. Sensitive identifiers are masked before retrieval, prompting, or logging.
3. **Find evidence.** Glossary expansion (SAR, DPD, "fraudulent transaction" → "fraud hold") → BM25 + FAISS → RRF. RBAC filters inside the retriever, and the cache key includes the role's access levels.
4. **Re-check and clean the evidence.** Authorization is checked again on the retrieved chunks (defense in depth). Each chunk is scanned for indirect injection; poisoned chunks are quarantined. If the user named an SOP, only that SOP is used; if two versions of a policy conflict, the newest wins and the conflict is reported.
5. **Should we even ask the model?** IDF-weighted coverage of the question by the context. Too low → abstain without calling the LLM (cheap and safe).
6. **Generate.** Strict JSON schema with claims and citations; documents are wrapped as untrusted, nonce-delimited data. If Ollama is down, the extractive fallback answers and the response says so.
7. **Verify, then respond.** Malformed output → abstain. Citations must point to chunks that were in the context. Each claim must share ≥60% of its terms with the cited text and *every number* must appear there. Unsupported claims are dropped; if groundedness falls below 0.6, abstain. Output is masked and checked for prompt leakage.

## Likely questions and good answers

**Why hybrid retrieval?** BM25 nails exact policy codes and terms ("FRD-46", "DTI"); dense retrieval handles paraphrase. RRF combines ranks without calibrating two different score scales.

**How do you stop hallucinated policies?** Three layers: (a) evidence sufficiency before generation; (b) citation validation — a claim citing a chunk not in context is rejected; (c) numeric grounding — in finance a wrong threshold is the most dangerous hallucination, so every number in a claim must appear in the cited text. A fault-injection stress test (fabricated citations, altered numbers, invented claims, malformed JSON) measures how many get through: 13/13 caught in the published run.

**How do you know RBAC holds?** It's enforced in the retriever, re-checked before generation, the cache is keyed by authorization context, and tests cover every role × restricted query × retrieval mode plus a deliberately poisoned retriever. The CI gate requires zero leaks across all configurations, using canary codes from restricted SOPs.

**Is prompt-injection detection solved?** No. The detector is one signal (0 false positives on the corpus, all held-out attacks caught, but small test sets and thin classifier margins). The real protection is structural: documents are treated as data, the model can only return claims that verify against authorized text, and the output is checked for leakage.

**Why not RAGAS?** It needs a judge LLM, which makes CI non-deterministic and dependent on a model service. I implemented transparent equivalents (fact recall, citation correctness, claim-level faithfulness, context precision/recall) that run in seconds.

**What would you do next?** Evaluate a real local LLM (`--with-ollama`), add an NLI/judge-LLM faithfulness report (non-gating), grow and diversify the labelled set beyond templated SOPs, and test the Compose stack and PostgreSQL migrations in CI.

**What was hard / what did the gate catch?** The first full evaluation failed: citation correctness 0.61. The cause was that many synthetic SOPs share templates with different thresholds, so answers mixed numbers from look-alike documents. Targeting explicitly named SOPs and de-duplicating template sentences fixed it (0.99) without touching the thresholds. It also exposed that running evaluation inside the API polluted production metrics, so evaluation now runs with telemetry off.

## Numbers to remember (published run, hashing-fallback embeddings)

* Answer correctness 0.94 · citation correctness 0.99 · unanswerable abstention 1.00 · injection block 1.00 · RBAC leaks 0
* Stress test: 13/13 injected faults caught · held-out queries: 93% answered with the right SOP cited
* Retrieval (hybrid): Recall@5 1.00, MRR 0.73 (with MiniLM in the original 200k run: MRR 0.93)
* Honest caveat: the answers evaluated came from the deterministic extractive generator; no LLM was reachable in the build environment.
