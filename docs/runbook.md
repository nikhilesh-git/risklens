# RiskLens Pipeline SOPs & Operations Runbook

## 1. Local Full Stack Startup (Docker Compose)
1. Copy `.env.example` to `.env`; set `GRAFANA_ADMIN_PASSWORD`, `RISKLENS_API_KEYS`, and the DB password.
2. Start services: `docker compose up -d --build` (`postgres` → `migrate` → `mlflow`, `prefect`, `api` → `prometheus` → `grafana`). Add `--profile llm` for the local Ollama server and model pull.
3. Verify health: `curl http://localhost:8000/health` (check `dependencies.llm.status`: `ok` = Ollama answering, `fallback` = extractive fallback in use).
4. Dashboards: Grafana `http://localhost:3000` → folder **RiskLens**. Prometheus `http://localhost:9090/alerts`.
5. Stop: `docker compose --profile llm down` (add `-v` to delete volumes).

## 1b. Database Migrations
- Baseline: `sql/schema.sql`. Changes: add `sql/migrations/NNNN_description.sql` (portable SQL; `SERIAL` is rewritten for SQLite).
- Apply: `make migrate` or `python -m risklens.migrations`; status: `python -m risklens.migrations --status`.
- Compose runs the one-shot `migrate` service before the API; the API also applies pending migrations idempotently at startup.

## 2. Standard Batch Execution Order
1. **Generate & Load**: `make generate-data && make load-db`
2. **Validate & Quarantine**: `make validate` -> inspects `artifacts/validation/profile_report.md` and `validation_quarantine`.
3. **Feature Engineering**: `make features` -> refreshes `docs/feature_notes.md` and computes point-in-time SQL features.
4. **Graph Entity Resolution**: `make graph` -> detects connected-component fraud rings (`artifacts/graph/fraud_rings.json`).
5. **Embeddings Refresh**: `make embeddings` -> updates versioned FAISS indexes and `lineage.json`.
6. **Train & Register**: `make train` -> runs leakage check, time-split LightGBM training, error analysis, and MLflow registration.
7. **RAG Offline Gate**: `make rag-eval` -> enforces `Recall@5 >= 0.80` and 0 RBAC leaks.
7b. **RAG Answer Gate**: `make eval-gate` -> retrieval + answer evaluation + guardrail stress test + regression check against `docs/evaluation/baseline_metrics.json`. After an intentional, reviewed improvement: `python -m risklens.rag.full_eval --publish-docs --update-baseline`.
8. **Drift Monitoring**: `make monitor` -> emits `artifacts/monitoring/drift_report.html` and `.md`.

## 3. Incident Response Playbook
- **Quarantine Spike (> 2% rejected rows)**: Inspect `validation_quarantine` grouped by `failure_reason`; pause downstream training flow until upstream schema mismatch is resolved.
- **Data Leakage Gate Failure (`DataLeakageError`)**: Do not bypass `check_for_leakage`. Verify `risklens/features/registry.yaml` and confirm no post-application columns entered the training frame.
- **Drift Alert Triggered (`PSI >= 0.25` or `KS >= 0.15`)**: Review `artifacts/monitoring/drift_report.html` to distinguish macro credit-quality shifts from upstream feature pipeline bugs; trigger recalibration/retraining via Prefect `training_evaluation_registry_flow`.
- **RAG Regression Gate Failure**: Compare `artifacts/rag/rag_eval_report.md` across BM25/dense/hybrid before deploying chunker or embedding updates.

## 4. RAG / LLM Incident Playbook
- **`rbac_context_violation` security event or `RBACContextViolation` alert**: treat as a P1. A restricted chunk reached the post-retrieval check (it was blocked, but the retriever or cache is wrong). Inspect `security_events` by `request_id`, clear the retrieval cache (restart API), run `pytest tests/test_guardrails.py -k leakage`.
- **Prompt-injection spike**: review `security_events` (`prompt_injection_direct` / `_indirect`) — details hold signal names and fingerprints only. For indirect events, inspect the quoted `doc_id`/`chunk_id` in the source SOP and correct it at the source.
- **LLM fallback active (`LLMErrorsWithFallback`)**: answers are still grounded but extractive. Check `docker compose logs ollama`, `ollama list` (model pulled?), and `RISKLENS_LLM_TIMEOUT_S`.
- **Abstention rate high**: check `risklens_rag_abstentions_total` by reason. `insufficient_evidence` → corpus gap or glossary gap; `insufficient_grounding` → the model is paraphrasing numbers/terms away from the source (review prompt/model); `malformed_llm_output` → the model ignores JSON mode (try another model).
- **Eval gate failing in CI**: open the uploaded `rag-evaluation-report` artifact; fix the regression. Never lower `quality_gates.yaml` thresholds without a changelog entry in `docs/evaluation/README.md`.
