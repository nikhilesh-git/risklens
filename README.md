# RiskLens — End-to-End Credit Risk & Fraud Data Intelligence Platform

RiskLens is a reproducible, production-structured Data Intelligence platform for **credit default risk**, **entity-resolution fraud detection**, and **RBAC-enforced policy retrieval (RAG)**. It covers raw data validation and quarantine, point-in-time SQL/PySpark feature engineering, automated leakage gates, MLflow experiment tracking and registry transitions, NetworkX fraud-ring graphs, PyTorch + sentence-transformer FAISS embeddings, offline-evaluated hybrid RAG, drift monitoring, Prefect orchestration, and FastAPI serving with SQL audit logging.

---

## Architecture

```mermaid
flowchart LR
    RAW["Synthetic Data Generator<br/>(200k customers, tx, bureau, CRM, apps, 60 SOPs)"] --> VAL["Pandera Validation & Profiler<br/>(Quarantine Table)"]
    VAL --> FEAT["Point-in-Time Features<br/>(PostgreSQL SQL + PySpark + Pandas + YAML Registry)"]
    VAL --> GRAPH["NetworkX Entity Resolution<br/>(Connected-Component Fraud Rings)"]
    VAL --> EMB["Embeddings & FAISS<br/>(MiniLM CRM + PyTorch Entity Autoencoder)"]
    FEAT --> TRAIN["LightGBM + Leakage Gate<br/>(Time Split, MLflow Tracking & Registry)"]
    GRAPH --> TRAIN
    VAL --> RAG["Hybrid Policy RAG<br/>(BM25 + FAISS + RRF + RBAC Filter)"]
    TRAIN --> API["FastAPI Serving<br/>(/score, /retrieve, /health + SQL Audit Log)"]
    RAG --> API
    GRAPH --> API
    TRAIN --> MON["Drift & Anomaly Monitor<br/>(PSI / KS + HTML & MD Reports)"]
    PREF["Prefect Orchestration<br/>(Nightly, Training, Monitoring Flows)"] -.-> VAL
    PREF -.-> TRAIN
    PREF -.-> MON
```

---

## Tech Stack
- **Data & Compute**: Python 3.11+ (3.11 in Docker, verified locally on 3.13), PostgreSQL 16 (with SQLite local test compatibility), pandas, PySpark (local mode), Pandera, NetworkX
- **ML & Deep Learning**: LightGBM, scikit-learn, SciPy, PyTorch, MLflow
- **Retrieval & Context Engineering**: `sentence-transformers` (`all-MiniLM-L6-v2`), FAISS (`faiss-cpu`), `rank_bm25`, Reciprocal Rank Fusion (RRF), optional local Ollama generation
- **Serving & Orchestration**: FastAPI, Uvicorn, Pydantic v2, Prefect
- **Engineering Hygiene**: `pytest`, `ruff`, `black`, `mypy`, `pre-commit`, GitHub Actions CI, Docker Compose

---

## Quickstart

### Option 1: Docker Compose (PostgreSQL + MLflow + Prefect + FastAPI + OpenJDK/PySpark)
```bash
cp .env.example .env
docker compose up -d --build
curl http://localhost:8000/health
```

### Option 2: Local Python Environment (`make`)
```bash
python -m venv .venv
.venv\Scripts\activate  # or: source .venv/bin/activate
make setup

# Run the full 200k end-to-end pipeline + local load test (updates RESULTS.md)
make e2e

# Or run individual stages:
make generate-data      # Generate 200k customers + 1.2M transactions + 60 SOPs
make validate           # Pandera schemas, profiling report, quarantine bad rows
make features           # Generate docs/feature_notes.md + point-in-time features
make graph              # NetworkX entity resolution + fraud-ring features
make train              # Leakage gate + time-split LightGBM + MLflow registry
make embeddings         # MiniLM CRM + PyTorch entity autoencoder + FAISS index
make rag-eval           # 90-question RAG benchmark + Recall@5 CI gate
make monitor            # PSI/KS drift + simulated drifted batch alert report
make serve              # Start FastAPI on :8000
```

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

## Documentation & Governance
- **Verified Run Metrics**: [`RESULTS.md`](RESULTS.md)
- **Feature Registry & Auto-Generated Notes**: [`risklens/features/registry.yaml`](risklens/features/registry.yaml) & [`docs/feature_notes.md`](docs/feature_notes.md)
- **Dataset Cards**: [`docs/dataset_cards/`](docs/dataset_cards/) (`customers.md`, `transactions.md`, `credit_bureau.md`, `crm_collections.md`, `loan_applications.md`, `policies.md`)
- **Operations Runbook & Release Checklist**: [`docs/runbook.md`](docs/runbook.md), [`docs/release_checklist.md`](docs/release_checklist.md)

---

## Limitations & Ethics
- **Synthetic Data Only**: All borrower profiles, transactions, bureau snapshots, CRM notes, and policy SOPs are synthetically generated (`data/generate_synthetic.py`). Model scores and metrics reflect synthetic relationships and must not be treated as calibrated for production underwriting without real portfolio validation.
- **No PII & Privacy Controls**: No real personally identifiable information is used anywhere in the repository. Synthetic identifiers (`phone_hash`, `address_hash`, `primary_device_hash`, `customer_id`) are salted HMAC-SHA256 hashes (`risklens/privacy.py`), and API audit logs mask customer identifiers prior to persistence.
- **Access Control & Fairness**: Policy retrieval enforces fail-closed role-based access (`collections_agent` cannot retrieve `fraud_investigation_only` SOPs), and segmented error analysis reports slice performance across credit score, income, and activity bands to surface disparate failure modes.
- **Future Work**: Automated scheduled Prefect deployment triggers (cron/interval workers) and optional local Ollama LLM faithfulness scoring (`--with-ollama`) in CI.
- **Verified Runtimes**: End-to-end 200k pipeline verified locally (`RESULTS.md`), full 20/20 `pytest` suite (including PySpark parity) verified in Docker (`python:3.11-slim` + OpenJDK 21), and multi-container `docker compose` stack (`postgres` + `mlflow` + `prefect` + `api`) verified live with 1,904,810 rows loaded into PostgreSQL 16.
