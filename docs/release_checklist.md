# RiskLens Production Release Checklist

- [ ] **Lint & Types**: `ruff check`, `black --check`, and `mypy risklens` pass with zero errors.
- [ ] **Unit & Integration Tests**: `pytest -v` passes across validation, feature parity (SQL/Pandas/PySpark), leakage gate, graph rings, embeddings, RAG, API, monitoring, and Prefect flows.
- [ ] **Data Leakage Gate**: `check_for_leakage` confirms all model features are registered and leakage-free (`post_app_*` blocked).
- [ ] **Model Registry & Error Analysis**: Both `default_lgbm` and `fraud_lgbm_with_graph` logged to MLflow with `feature_version`, `data_hash`, calibration metrics, and segmented `error_analysis_*.md`.
- [ ] **RAG CI Gate & RBAC**: Hybrid `section_aware` `Recall@5 >= 0.80` and `rbac_leaks == 0` verified across all 90 eval questions.
- [ ] **Serving & Auditability**: `GET /health` returns `status=ok`; `/score` and `/retrieve` write masked traceability rows to `api_audit_log`.
- [ ] **RESULTS.md Updated**: Metrics reflect the latest verified run (`python -m scripts.run_e2e`).
