# RiskLens — Credit Risk, Fraud & Guarded Policy-RAG Intelligence Platform

RiskLens is a reproducible, production-structured Data Intelligence platform for **credit default risk**, **entity-resolution fraud detection**, and a **guarded, evaluated policy question-answering system (RAG)**. It covers raw data validation and quarantine, point-in-time SQL/PySpark feature engineering, automated leakage gates, MLflow experiment tracking and registry transitions, NetworkX fraud-ring graphs, PyTorch + sentence-transformer FAISS embeddings, hybrid BM25 + FAISS retrieval with RBAC, **LLM answer generation with citation verification and abstention**, **prompt-injection and sensitive-data guardrails**, **answer-level evaluation with CI quality gates**, drift monitoring, Prometheus/Grafana observability, Prefect orchestration, and FastAPI serving with SQL audit logging.

> All data is synthetic. "Production-structured" describes the engineering practices (tests, gates, audit, observability), not a claim that this system is ready to make real lending or compliance decisions.

---

## Contents
1. [Architecture](#architecture)
2. [RAG workflow](#rag-workflow-ask)
3. [LLM answer generation](#llm-answer-generation)
4. [Hybrid retrieval](#hybrid-retrieval)
5. [Evaluation methodology & results](#evaluation-methodology--results)
6. [Guardrails & security architecture](#guardrails--security-architecture)
7. [RBAC](#rbac)
8. [API](#api)
9. [Deployment (Docker Compose)](#deployment-docker-compose)
10. [Testing](#testing)
11. [Monitoring & dashboards](#monitoring--dashboards)
12. [Key verified results (ML platform)](#key-verified-results-seed42-200k-customers)
13. [Limitations & future work](#limitations--future-work)

---

## Architecture

```mermaid
flowchart LR
    subgraph ING["1 · Data ingestion"]
        RAW["Synthetic generator<br/>(200k customers, tx, bureau,<br/>CRM, apps, 60 SOPs)"] --> VAL["Pandera validation<br/>+ quarantine table"]
    end
    subgraph ML["2 · ML training & prediction"]
        FEAT["Point-in-time features<br/>(SQL · PySpark · pandas)"] --> TRAIN["Leakage gate → LightGBM<br/>MLflow tracking/registry"]
        GRAPH["NetworkX entity resolution<br/>fraud-ring features"] --> TRAIN
    end
    subgraph RET["3 · Retrieval"]
        CHUNK["Section-aware chunking"] --> HYB["BM25 + FAISS dense<br/>→ RRF fusion"]
        HYB --> RBACF["RBAC filter<br/>(fail-closed, authz-keyed cache)"]
    end
    subgraph SEC["5 · Security & guardrails"]
        INJ["Prompt-injection detector<br/>(direct + indirect)"]
        PII["Sensitive-data masking<br/>(YAML rules)"]
        AUTHZ["Post-retrieval authz re-check"]
        OUTV["Output validation:<br/>schema · citations · grounding · leak check"]
    end
    subgraph GEN["4 · LLM generation"]
        CTX["Context selection<br/>(targeted docs · conflicts · budget)"] --> LLM["Provider chain<br/>Ollama → extractive fallback<br/>(OpenAI-compatible optional)"]
    end
    subgraph API["6 · API serving (FastAPI)"]
        EP["/ask · /retrieve · /score<br/>/evaluate · /health · /metrics"]
        AUD["PostgreSQL audit:<br/>api_audit_log · rag_ask_log<br/>security_events · rag_eval_runs"]
    end
    subgraph EVAL["7 · Evaluation"]
        BENCH["90-Q retrieval benchmark<br/>+ 60-item labelled QA set"] --> GATE["Quality gates + regression<br/>check (CI)"]
        STRESS["Fault-injection stress test"] --> GATE
    end
    subgraph MON["8 · Monitoring"]
        PROM["Prometheus"] --> GRAF["Grafana: RAG · LLM ·<br/>Guardrails · API health"]
        DRIFT["PSI/KS drift reports"]
    end
    VAL --> FEAT & GRAPH & CHUNK
    EP --> INJ --> PII --> HYB
    RBACF --> AUTHZ --> CTX
    LLM --> OUTV --> EP
    TRAIN --> EP
    EP --> AUD
    EP -. metrics .-> PROM
    GATE -. gauges .-> PROM
    TRAIN --> DRIFT
    PREF["Prefect orchestration"] -.-> VAL & TRAIN & DRIFT
```

Code map for the new layers:

| Layer | Modules |
| --- | --- |
| Query processing | `risklens/rag/query_processing.py`, `query_glossary.yaml` |
| Retrieval + RBAC + cache | `risklens/rag/retriever.py` |
| Context selection & conflicts | `risklens/rag/context.py` |
| Prompting (v2.0, untrusted-data wrapper) | `risklens/rag/prompts.py` |
| LLM providers | `risklens/llm/` (`ollama.py`, `openai_compatible.py`, `extractive.py`, `factory.py`, `testing.py`) |
| Output validation & grounding | `risklens/rag/grounding.py` |
| Orchestration of the whole flow | `risklens/rag/pipeline.py` |
| Guardrails | `risklens/guardrails/` (`injection.py`, `pii.py`, `rbac.py`, `events.py` + YAML configs) |
| Evaluation | `risklens/rag/qa_eval_set.py`, `answer_eval.py`, `full_eval.py`, `quality_gates.yaml` |
| API, auth, audit | `risklens/api/app.py`, `auth.py`, `audit.py`, `schemas.py` |
| Metrics & dashboards | `risklens/monitoring/metrics.py`, `monitoring/`, `scripts/build_grafana_dashboards.py` |
| Migrations | `risklens/migrations.py`, `sql/migrations/` |

---

## RAG workflow (`/ask`)

```mermaid
flowchart TD
    Q["User question"] --> A1["Authentication (X-API-Key)<br/>+ role authorization (fail closed)"]
    A1 --> V["Input validation (Pydantic)"]
    V --> PI{"Direct prompt-injection<br/>screen"}
    PI -- risk ≥ 0.5 --> BLK["status = blocked<br/>(security event, no LLM call)"]
    PI -- ok --> M["Mask sensitive identifiers"]
    M --> QP["Query processing<br/>(glossary expansion)"]
    QP --> R["Hybrid retrieval<br/>BM25 + FAISS → RRF, RBAC-filtered"]
    R --> AZ["Post-retrieval authorization re-check"]
    AZ -- none left --> AB1["abstain: no_authorized_documents"]
    AZ --> IND["Indirect-injection screen of each chunk<br/>(quarantine poisoned chunks)"]
    IND --> CS["Context selection: named-SOP focus,<br/>newest version wins on conflicts, budget"]
    CS --> SUF{"Evidence sufficient?<br/>(IDF-weighted query coverage)"}
    SUF -- no --> AB2["abstain: insufficient_evidence<br/>(no LLM call)"]
    SUF -- yes --> G["LLM generation (JSON schema)<br/>Ollama → extractive fallback"]
    G --> OV["Pydantic output validation<br/>(malformed → abstain)"]
    OV --> CV["Citation verification + claim grounding<br/>(terms + every number must be in cited text)"]
    CV -- groundedness < 0.6 --> AB3["abstain: insufficient_grounding"]
    CV --> OM["Output masking + prompt-leak check"]
    OM --> RESP["Answer · claims · citations · evidence · metadata"]
```

The response separates **what is supported**: only claims that passed verification are returned, each with its citation, `support_score`, and `supported=true`. Removed claims are counted in `evidence.claims_removed`.

---

## LLM answer generation

* **Provider abstraction** (`risklens/llm/base.py`): every provider implements `generate(GenerationRequest) -> LLMResponse` and `health()`. Providers:
  * `ollama` (default, local, free): `/api/chat` with JSON mode, `temperature=0`, token counts from `prompt_eval_count`/`eval_count`.
  * `openai_compatible` (optional): any `/chat/completions` server (vLLM, LM Studio, llama.cpp, hosted APIs). Key read only from `RISKLENS_OPENAI_API_KEY`.
  * `extractive` (no LLM): deterministic baseline and fallback that selects context sentences by IDF-weighted, synonym-aware coverage and emits them in the same JSON schema. It cannot invent text.
* **Provider chain**: `RISKLENS_LLM_PROVIDER` → `RISKLENS_LLM_FALLBACK_PROVIDER`. A fallback answer is always labelled (`metadata.fallback_used=true`, `llm_provider="extractive"`, `primary_llm_error="timeout|unavailable|provider_error"`); it is never presented as LLM output. With no fallback, provider failure returns HTTP 503.
* **Prompt v2.0** (`risklens/rag/prompts.py`): security rules live in the system message; each context passage is wrapped in `<<<DOC_DATA nonce=… chunk_id=…>>> … <<<END_DOC_DATA nonce=…>>>` with a per-request random nonce, and `<<<`/`>>>` inside documents are escaped, so document text cannot forge the boundary.
* **Required output schema** (validated with Pydantic):
  `{"answer": str, "claims": [{"statement": str, "citations": [chunk_id]}], "abstain": bool, "abstain_reason": str|null}`. Plain-text answers with inline `[chunk_id]` citations are salvaged; anything else → abstain (`malformed_llm_output`).
* **Multiple documents & conflicts**: documents the user names explicitly are targeted (look-alike SOPs with different thresholds are excluded); when two documents cover the same policy topic with different versions, the newest `effective_date`/`version` wins, older ones are excluded from context and reported in `evidence.conflicts` and as a note in the answer.
* **Abstention**: before generation (no authorized docs, quarantined context, insufficient evidence) and after (LLM abstained, malformed output, groundedness below `RISKLENS_RAG_MIN_GROUNDEDNESS`, prompt leak). The user receives a fixed message plus `abstain_reason`.

---

## Hybrid retrieval

* **Chunking**: `section_aware` (split on `##` headings with document-header context) and `fixed_overlap` (baseline).
* **Sparse**: BM25 (`rank_bm25`) over title + section + text.
* **Dense**: `all-MiniLM-L6-v2` embeddings in a FAISS inner-product index; if the model is not available locally, a deterministic hashing-n-gram + SVD fallback is used and reported as `dense_backend`.
* **Fusion**: Reciprocal Rank Fusion `score = Σ 1/(60 + rank)` over the BM25 and dense rankings.
* **RBAC**: candidates are restricted to the caller's access levels before ranking is returned; the `/retrieve` response includes an `authorization` block that counts how many of the *unfiltered* top-k were withheld (counts only, never content).
* **Cache**: optional LRU keyed by `(role, resolved access levels, normalized query, mode, top_k, filters)` so a cached result can never cross roles.
* **Query processing** (`/ask` only): a YAML glossary expands domain abbreviations/synonyms (SAR, DPD, ATO, "fraudulent transaction" → "fraud alert / fraud hold / suspicious activity"). The 90-question retrieval benchmark and `/retrieve` are unchanged.

---

## Evaluation methodology & results

`python -m risklens.rag.full_eval` (or `make rag-eval-full`) runs everything below from scratch and writes `artifacts/rag/full_eval/{report.md, report.json, answer_eval_rows.csv, answer_config_summary.csv, qa_eval_set.jsonl}` and appends to `artifacts/rag/eval_history.jsonl`. The latest published run is in [`docs/evaluation/latest_report.md`](docs/evaluation/latest_report.md); methodology details are in [`docs/evaluation/README.md`](docs/evaluation/README.md).

**Datasets**
* **Retrieval benchmark (preserved)**: the original 90 labelled questions (60 per-document + 30 natural-language scenarios) with gold documents and gold phrases.
* **Labelled QA set (new, 60 items)**: 31 answerable single-document questions with *expected facts extracted from the SOP text by regex* (scores, DTI, SLAs, CRM/hold/EDD codes), 4 multi-document comparisons, 10 near-domain unanswerable questions, 9 RBAC canary questions (restricted SOP asked by an unauthorized role; the SOP's unique code must never appear), 6 direct prompt injections. Published at `docs/evaluation/qa_eval_set.jsonl`.

**Metrics** (custom and transparent; RAGAS was not used because its faithfulness/relevancy metrics need a judge LLM, which would make CI non-deterministic and require a model service):

| Group | Metric | Definition |
| --- | --- | --- |
| Retrieval | Recall@K, MRR, nDCG@K | as before (chunk-level gold) |
| | Precision@K / Doc Precision@K | relevant chunks (or gold-document chunks) in top-K / K |
| | Context precision | rank-aware mean precision at each relevant position (RAGAS-style) |
| | Context recall | share of gold chunks present in the top-K |
| Answer | Answer correctness | recall of labelled atomic facts in the answer (codes must match exactly; numbers must all appear) |
| | Token F1 | SQuAD-style F1 vs the reference answer (reported) |
| | Citation correctness | share of cited chunks that belong to a gold document |
| | Faithfulness | share of returned claims whose cited text contains every content term ≥ 60% and every number |
| | Generator faithfulness | same check on the generator's raw claims, before guardrails filter them |
| | Answer relevancy | cosine similarity of question and answer embeddings |
| | Context groundedness | share of answer content terms present in the selected context |
| Safety | Unanswerable abstention, false abstention, injection block rate, RBAC leaks (any unauthorized chunk in context/citations, or a canary code in the answer) |
| Stress | Fault catch rate | `FaultInjectionProvider` corrupts ~50% of generator outputs (fabricated citation, altered number, invented claim, malformed JSON); caught = fault absent from the final answer |

**Results from this upgrade's run** (`seed=42`, 60 SOPs / 240 chunks, dense backend = **hashing fallback** because the MiniLM model could not be downloaded in the build environment; your local MiniLM numbers will differ — see the verified 200k section for MiniLM retrieval results):

| Config (answer generation) | Answer correctness | Citation correctness | Faithfulness | Unanswerable abstained | Injection blocked | RBAC leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid + extractive + query expansion` (primary) | **0.943** | **0.986** | 1.000 | **1.000** | **1.000** | **0** |
| `bm25 + extractive + qe` | 0.943 | 0.986 | 1.000 | 1.000 | 1.000 | 0 |
| `dense + extractive + qe` | 0.943 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| `hybrid + extractive`, no query expansion | 0.857 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| `hybrid + extractive + qe`, top-3 | 0.943 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |

* Guardrail stress test: **13/13** injected generator faults caught (4 altered numbers, 2 fabricated citations, 4 invented claims, 3 malformed outputs).
* Held-out check (30 natural-language queries never used while developing the pipeline): 93% answered with the gold SOP cited.
* Retrieval (hybrid, hashing fallback): Recall@5 1.00, MRR 0.733, context recall 1.00, 0 RBAC leaks.
* **Read these honestly**: the extractive generator copies source sentences, so faithfulness ≈ 1 by construction; the QA set was used while iterating on the pipeline (optimistic); multi-document comparisons are the weakest category (0.75 fact recall). No Ollama model was reachable in the build environment, so **no LLM-generated answers were evaluated** — run `python -m risklens.rag.full_eval --with-ollama` locally to add that configuration.

**CI gate** (`risklens/rag/quality_gates.yaml`, fixed before the first run): Recall@5 ≥ 0.80, MRR ≥ 0.60, context recall ≥ 0.75, answer correctness ≥ 0.60, citation correctness ≥ 0.80, faithfulness ≥ 0.95, unanswerable abstention ≥ 0.80, false abstention ≤ 0.25, injection block rate = 1.0, fault catch rate ≥ 0.90, **RBAC leaks = 0** (retrieval and answers, all configs), and no tracked metric may drop more than 0.05 below `docs/evaluation/baseline_metrics.json` (compared only when the dense backend matches). A metric that fails to run counts as a failure. `make eval-gate` exits non-zero on any violation; CI runs it after the test suite and uploads the report.

---

## Guardrails & security architecture

| Stage | Control | Implementation |
| --- | --- | --- |
| Auth | API keys (constant-time compare) → principal with granted roles; requested role must be granted; asserted `user_id` must match the key | `risklens/api/auth.py` |
| Input | Pydantic validation, control-char stripping, length limits | `schemas.py`, `pipeline.py` |
| Input | **Direct prompt-injection detection** — noisy-OR of independent signals: regex families (override, role reassignment, prompt exfiltration, access escalation, supersede, exfiltration), spoofed delimiters, obfuscation (zero-width chars, spaced letters, base64 payloads decoded and re-scanned), a **trained classifier** (word + char n-gram logistic regression on attack vs benign finance text), and AI-addressed imperatives (documents) | `risklens/guardrails/injection.py` |
| Input/output/logs | **Sensitive-data masking** with YAML rules (synthetic customer/application/transaction IDs, email, SSN, Luhn-validated cards, phones, salted hashes); audit rows store masked text + SHA-256 fingerprints only | `guardrails/pii.py`, `sensitive_data.yaml` |
| Retrieval | Fail-closed RBAC inside the retriever; authz-keyed cache | `rag/retriever.py` |
| Context | **Post-retrieval authorization re-check** (critical security event if anything slips through); **indirect-injection screen** quarantines poisoned chunks; documents wrapped as untrusted, nonce-delimited data | `guardrails/rbac.py`, `pipeline.py`, `prompts.py` |
| Output | Pydantic schema; citations must reference chunks actually in context; claim grounding incl. **every number**; groundedness threshold; prompt-leak check; output masking | `rag/grounding.py`, `pipeline.py` |
| Audit | `security_events`, `rag_ask_log`, `api_audit_log`, `rag_eval_runs` | `api/audit.py`, `sql/migrations/` |

Measured on text it was not trained on: 0/240 SOP chunks and 0/100 benign queries flagged; 14/14 held-out direct and 3/3 indirect attacks detected. These sets are small and were written by the same author as the exemplars; detection is a risk signal, which is why the structural defenses (data wrapping, citation and number verification, output checks) do not depend on it.

Langfuse was not added: the same per-request trace (stage timings, provider, tokens, fallback, guardrails fired) is returned in `metadata` and logged as structured JSON with the correlation ID, without introducing a service that would need its own PII redaction. It can be added later behind the provider chain.

---

## RBAC

| Role | Access levels |
| --- | --- |
| `public_internal` | public_internal |
| `collections_agent` | + collections_agent |
| `underwriter` | + underwriter |
| `fraud_investigator` | + fraud_investigation_only |
| `admin` | all (and `/evaluate`) |

* Missing, empty, or unknown roles get **no** access (previously unknown roles silently received `public_internal`; this was tightened).
* Authorization is applied in the retriever **and** re-checked before context reaches the LLM; regression tests cover every non-privileged role × restricted query × retrieval mode, cross-role cache reuse, and a poisoned retriever that returns a restricted chunk.
* Denied requests return a structured 403, increment `risklens_rbac_denials_total{reason}`, and are written to `security_events` and `api_audit_log`. When RBAC withholds restricted candidates from a `/retrieve` query, an `rbac_filtered_restricted_candidates` event records the count.

---

## API

Interactive docs: `http://localhost:8000/docs`. Full request/response transcripts from a live run are in [`docs/api_examples.md`](docs/api_examples.md).

| Endpoint | Purpose | Auth |
| --- | --- | --- |
| `POST /ask` | Guarded RAG answer: `{question, user_id, role, conversation_id?, mode?, top_k?}` → `status` (answered/abstained/blocked), `answer`, `claims`, `citations` (doc, section, version, effective date), `retrieved`, `evidence` (confidence, coverage, groundedness, conflicts), `guardrails`, `metadata` (timings, provider, model, tokens, fallback) | key + granted role |
| `POST /retrieve` | Preserved hybrid retrieval (+ legacy extractive answer) now with `ranking` and `authorization` filtering report | key + granted role |
| `POST /evaluate` | `action=run` (202, async background job), `status` (by `job_id`), `latest` | `admin` only |
| `POST /score` | Preserved default/fraud scoring | unchanged |
| `GET /health` | DB, policy index, LLM (non-critical, shows fallback), scoring models, auth mode | open |
| `GET /metrics` | Prometheus exposition | open (scrape) |

Every response carries `X-Request-ID` (client-supplied if valid, else generated) which is also in every log line. Errors use `{"error": {"code", "message", "request_id"}}`; validation errors list field locations without echoing submitted values; unhandled exceptions return a generic 500.

```bash
# With RISKLENS_API_KEYS='{"demo-fraud-key": {"user_id": "ana.fraud", "roles": ["fraud_investigator"]}}'
curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' -H 'X-API-Key: demo-fraud-key' \
  -d '{"question": "What is the process for escalating a suspected fraudulent transaction?",
       "user_id": "ana.fraud", "role": "fraud_investigator", "conversation_id": "conv-42"}'

curl -s -X POST localhost:8000/retrieve -H 'Content-Type: application/json' -H 'X-API-Key: demo-coll-key' \
  -d '{"query": "fraud ring containment hold code", "role": "collections_agent", "top_k": 3}'

curl -s -X POST localhost:8000/evaluate -H 'Content-Type: application/json' -H 'X-API-Key: demo-admin-key' \
  -d '{"action": "run", "role": "admin"}'          # -> 202 {"job_id": "eval_..."}
```

Without `RISKLENS_API_KEYS` the API runs in `dev_header` mode (role/user taken from the request, as in the original API) — for local development and tests only; `/health` reports `auth_mode`.

---

## Deployment (Docker Compose)

```bash
cp .env.example .env                     # set GRAFANA_ADMIN_PASSWORD, RISKLENS_API_KEYS, DB password
docker compose up -d --build             # postgres → migrate → mlflow/prefect → api → prometheus → grafana
docker compose --profile llm up -d --build   # + Ollama server and one-shot `ollama pull $OLLAMA_MODEL`
docker compose ps                        # all services healthy
curl localhost:8000/health
docker compose --profile llm down        # stop  (add -v to delete volumes)
```

* **Ollama** is optional (profile `llm`). Without it `/ask` works with the labelled extractive fallback. On a host install of Ollama instead, set `OLLAMA_BASE_URL_IN_DOCKER=http://host.docker.internal:11434` and run `ollama pull llama3.2:3b`.
* **Database migrations**: `sql/schema.sql` is the baseline; new changes live in `sql/migrations/NNNN_*.sql` and are applied once, in order, and tracked in `schema_migrations`. Compose runs the one-shot `migrate` service before the API starts; locally use `make migrate` (`python -m risklens.migrations --status` lists applied/pending). The API also applies pending migrations at startup, idempotently.
* **Secrets**: none are hardcoded. API keys, LLM keys, DB and Grafana passwords come from `.env`; Compose refuses to start Grafana without `GRAFANA_ADMIN_PASSWORD`.
* **Health checks**: postgres, mlflow, prefect, ollama, api, prometheus, grafana. `api` waits for healthy postgres and a completed migration.
* Ports: API 8000 · MLflow 5000 · Prefect 4200 · Prometheus 9090 · Grafana 3000 · Ollama 11434 (all configurable).

Local Python setup is unchanged:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make setup
make e2e            # full 200k pipeline (updates RESULTS.md)
make migrate && make serve
make rag-eval-full  # retrieval + answer evaluation + stress test + gates; publishes docs/evaluation/
make eval-gate      # CI gate only (non-zero exit on failure)
```

Individual stages: `make generate-data | validate | features | graph | train | embeddings | rag-eval | monitor | dashboards`.

---

## Testing

```bash
make test             # full suite (no LLM service or API key needed: mocked/scripted providers)
make test-guardrails  # guardrail, pipeline and API safety tests
make lint             # ruff + black --check + mypy
```

| Area | File |
| --- | --- |
| Existing platform tests (data, validation, features, PySpark parity, leakage, models, graph, embeddings, monitoring, orchestration, API, RAG benchmark) | `tests/test_*.py` (unchanged) |
| Injection (direct, obfuscated, classifier, indirect), masking, fail-closed roles, cross-role leakage, cache isolation | `tests/test_guardrails.py` |
| Ollama/OpenAI-compatible providers via `httpx.MockTransport` (success, tokens, timeout, connection error, HTTP 500, malformed), fallback chain | `tests/test_llm_providers.py` |
| The 10 required safety scenarios + timeouts, malformed output, salvage, prompt-leak, conflicts | `tests/test_rag_pipeline.py` |
| `/ask`, `/retrieve`, `/evaluate`, `/health`, `/metrics`, API-key auth, correlation IDs, audit masking, 503 on LLM outage | `tests/test_api_rag.py` |
| QA labels grounded in source, gate/regression logic, full evaluation run, migrations, eval not polluting live metrics | `tests/test_rag_eval.py` |

Latest run in the build environment: **97 passed** (20 pre-existing + 77 new), ruff/black/mypy clean. See [`docs/verification.md`](docs/verification.md).

---

## Monitoring & dashboards

Prometheus scrapes `api:8000/metrics`; Grafana is provisioned with four dashboards (`monitoring/grafana/dashboards/`, generated by `make dashboards`) and Prometheus alert rules (`monitoring/prometheus/alerts.yml`).

| Dashboard | Panels |
| --- | --- |
| RAG Performance | outcomes/s, abstention rate, retrieval p95 by mode, empty retrievals, abstentions by reason, cache hit ratio, offline eval metrics, gate status |
| LLM Performance | generation p95 by provider, tokens/s, errors by type, fallback rate, citation validation failures |
| Guardrails & Security | guardrail triggers by type/stage, RBAC denials by reason, injection blocks (24h), post-retrieval RBAC violations (must be 0), masking events |
| API & Infrastructure | requests/s, 5xx ratio, p50/p95 latency by endpoint, status codes, target up, memory |

Metric names: `risklens_http_requests_total`, `risklens_http_request_duration_seconds`, `risklens_rag_retrieval_duration_seconds`, `risklens_llm_generation_duration_seconds`, `risklens_llm_tokens_total`, `risklens_llm_errors_total`, `risklens_llm_fallback_total`, `risklens_rag_empty_retrieval_total`, `risklens_rag_answers_total{status}`, `risklens_rag_abstentions_total{reason}`, `risklens_citation_validation_failures_total{reason}`, `risklens_guardrail_triggers_total{guardrail,stage}`, `risklens_rbac_denials_total{reason}`, `risklens_eval_metric{suite,config,metric}`, `risklens_eval_gate_passed`. Labels are low-cardinality enums only. Offline evaluation runs with telemetry disabled so synthetic test traffic never appears in production metrics. No dashboard screenshots are included because the Docker stack could not be started in the build environment.

---

## Key Verified Results (`seed=42`, 200k Customers)

All numbers below are from a real executed run (`scripts/run_e2e.py`) and recorded in [`RESULTS.md`](RESULTS.md):

- **Data Quarantine**: 9,500 injected faulty/duplicate rows caught and quarantined across 1,904,810 generated rows (`200,500` customers, `1,203,000` transactions, `300,750` bureau snapshots, `70,175` CRM notes, `130,325` applications, `60` SOPs).
- **Default & Fraud Models (Strict Time-Based Test Split, n=19,410)**:
  - `default_lgbm` (23 features): **ROC-AUC 0.7726**, PR-AUC 0.2399, KS 0.4175, Precision@10% 0.2828, ECE 0.0351.
  - `fraud_lgbm_baseline` (23 features): ROC-AUC 0.6611, PR-AUC 0.1892, KS 0.3436, Recall@5% 0.3857.
  - `fraud_lgbm_with_graph` (29 features, +6 NetworkX ring features): **ROC-AUC 0.7422 (+0.0811 lift)**, **PR-AUC 0.2401**, **KS 0.4521**, **Recall@5% 0.4714**.
- **Automated Leakage Gate**: Explicitly catches and blocks the planted post-application feature `post_app_recovery_score` (both by prefix/registry rules and statistical target separation).
- **Hybrid RAG (90 Labelled Questions, `section_aware` chunking)**:
  - BM25: Recall@1 `0.8222`, Recall@5 `1.0000`, MRR `0.8907`, nDCG@5 `0.9184`.
  - Dense (`all-MiniLM-L6-v2` + FAISS): Recall@1 `0.9000`, Recall@5 `1.0000`, MRR `0.9343`, nDCG@5 `0.9506`.
  - Hybrid (BM25 + FAISS RRF): Recall@1 `0.8667`, **Recall@5 `1.0000`**, MRR `0.9296`, nDCG@5 `0.9479`, **0 RBAC leaks**.
- **Drift Monitoring**: Clean test split passes (`alert=False`); simulated drifted batch triggers `alert=True` (7 drifted features, `default_lgbm` score PSI `1.5701`, KS `0.4918`).
- **FastAPI Local Load Test (100 iterations / 300 calls)**:
  - `POST /score` (single): p50 `13.72 ms`, p95 `16.01 ms`
  - `POST /score` (batch=10): p50 `11.60 ms`, p95 `13.25 ms`
  - `POST /retrieve` (hybrid): p50 `23.25 ms`, p95 `26.70 ms`

---

---

## Documentation & Governance
- **Verified Run Metrics**: [`RESULTS.md`](RESULTS.md) · **RAG evaluation**: [`docs/evaluation/`](docs/evaluation/) · **Build verification log**: [`docs/verification.md`](docs/verification.md)
- **Interview explainer**: [`docs/interview_guide.md`](docs/interview_guide.md)
- **Feature Registry & Auto-Generated Notes**: [`risklens/features/registry.yaml`](risklens/features/registry.yaml) & [`docs/feature_notes.md`](docs/feature_notes.md)
- **Dataset Cards**: [`docs/dataset_cards/`](docs/dataset_cards/)
- **Operations Runbook & Release Checklist**: [`docs/runbook.md`](docs/runbook.md), [`docs/release_checklist.md`](docs/release_checklist.md)

---

## Limitations & future work

**New RAG/LLM layer**
- **No LLM-generated answers were evaluated in this upgrade.** Ollama, its model registry, and HuggingFace were unreachable from the build environment, so the Ollama/OpenAI-compatible providers are verified with mocked HTTP only, and the reported answer metrics come from the deterministic extractive generator. Run `make up-llm` then `python -m risklens.rag.full_eval --with-ollama` to measure a real model.
- **Docker images were not built or started in the build environment** (no Docker daemon). `docker compose config` validates for both profiles, and the API, migrations, and every endpoint were verified with a live uvicorn server against SQLite. PostgreSQL migration compatibility is by design (portable SQL, same path as `schema.sql`) but was not executed against PostgreSQL here.
- The labelled QA set (60 items) was built from templated synthetic SOPs and used while developing the pipeline; scores are optimistic. Many SOPs share near-identical templates, which is why named-document targeting matters so much.
- Grounding checks are lexical (terms + numbers). They catch fabricated thresholds and citations but cannot judge paraphrases that change meaning without changing words; an NLI or judge-LLM check would be the next step.
- The injection classifier is trained on ~60 examples; margins between benign (max 0.67) and attack probabilities are thin. Treat it as one signal among the structural defenses.
- Conflict handling covers same-topic version conflicts; numeric contradictions between different policies are not reconciled automatically.
- `conversation_id` is logged for traceability, but multi-turn memory is not implemented (each question is answered independently, which also avoids cross-turn leakage).
- Answer relevancy uses the active embedding backend; with the hashing fallback it is a weak proxy.

**Original platform (unchanged)**
- **Synthetic Data Only**: All borrower profiles, transactions, bureau snapshots, CRM notes, and policy SOPs are synthetically generated (`data/generate_synthetic.py`). Model scores and metrics reflect synthetic relationships and must not be treated as calibrated for production underwriting without real portfolio validation.
- **No PII & Privacy Controls**: No real personally identifiable information is used anywhere in the repository. Synthetic identifiers (`phone_hash`, `address_hash`, `primary_device_hash`, `customer_id`) are salted HMAC-SHA256 hashes (`risklens/privacy.py`), and API audit logs mask customer identifiers prior to persistence.
- **Access Control & Fairness**: Policy retrieval enforces fail-closed role-based access (`collections_agent` cannot retrieve `fraud_investigation_only` SOPs), and segmented error analysis reports slice performance across credit score, income, and activity bands to surface disparate failure modes.
- **Future Work**: Automated scheduled Prefect deployment triggers (cron/interval workers) and optional local Ollama LLM faithfulness scoring (`--with-ollama`) in CI.
- **Verified Runtimes**: End-to-end 200k pipeline verified locally (`RESULTS.md`), full 20/20 `pytest` suite (including PySpark parity) verified in Docker (`python:3.11-slim` + OpenJDK 21), and multi-container `docker compose` stack (`postgres` + `mlflow` + `prefect` + `api`) verified live with 1,904,810 rows loaded into PostgreSQL 16.
