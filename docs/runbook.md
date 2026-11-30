# RiskLens Pipeline SOPs & Operations Runbook

## 1. Local Full Stack Startup (Docker Compose)
1. Copy `.env.example` to `.env`.
2. Start services: `docker compose up -d --build` (`postgres`, `mlflow`, `prefect`, `api`).
3. Verify health: `curl http://localhost:8000/health`.

## 2. Standard Batch Execution Order
1. **Generate & Load**: `make generate-data && make load-db`
2. **Validate & Quarantine**: `make validate` -> inspects `artifacts/validation/profile_report.md` and `validation_quarantine`.
3. **Feature Engineering**: `make features` -> refreshes `docs/feature_notes.md` and computes point-in-time SQL features.
4. **Graph Entity Resolution**: `make graph` -> detects connected-component fraud rings (`artifacts/graph/fraud_rings.json`).
5. **Embeddings Refresh**: `make embeddings` -> updates versioned FAISS indexes and `lineage.json`.
6. **Train & Register**: `make train` -> runs leakage check, time-split LightGBM training, error analysis, and MLflow registration.
7. **RAG Offline Gate**: `make rag-eval` -> enforces `Recall@5 >= 0.80` and 0 RBAC leaks.
8. **Drift Monitoring**: `make monitor` -> emits `artifacts/monitoring/drift_report.html` and `.md`.

## 3. Incident Response Playbook
- **Quarantine Spike (> 2% rejected rows)**: Inspect `validation_quarantine` grouped by `failure_reason`; pause downstream training flow until upstream schema mismatch is resolved.
- **Data Leakage Gate Failure (`DataLeakageError`)**: Do not bypass `check_for_leakage`. Verify `risklens/features/registry.yaml` and confirm no post-application columns entered the training frame.
- **Drift Alert Triggered (`PSI >= 0.25` or `KS >= 0.15`)**: Review `artifacts/monitoring/drift_report.html` to distinguish macro credit-quality shifts from upstream feature pipeline bugs; trigger recalibration/retraining via Prefect `training_evaluation_registry_flow`.
- **RAG Regression Gate Failure**: Compare `artifacts/rag/rag_eval_report.md` across BM25/dense/hybrid before deploying chunker or embedding updates.
