# Build Verification Record — RAG/LLM/Guardrails Upgrade (2026-12-07)

Everything below was executed in the build environment (Linux, Python 3.13, 2 vCPU). Items that could **not** be executed there are listed explicitly at the end.

| # | Check | Command | Result |
| --- | --- | --- | --- |
| 1 | Baseline (before changes) | `pytest` | 20 passed |
| 2 | Full suite after upgrade | `pytest -rA` | **97 passed** (20 pre-existing, unmodified + 77 new) in 77 s |
| 3 | Lint / format / types | `ruff check`, `black --check`, `mypy risklens` | all clean (64 source files type-checked) |
| 4 | Migrations | `python -m risklens.migrations` then `--status` | `Applied 1 migration(s): ['0001_rag_guardrails']`; re-run is a no-op (also tested) |
| 5 | Original pipeline end-to-end (CI smoke size) | `python -m scripts.run_e2e --n-customers 2000 --skip-load-test --no-results-md` | exit 0, `gate_passed: true` (RESULTS.md for the 200k run left untouched) |
| 6 | Live API | `uvicorn risklens.api.app:app` with `RISKLENS_API_KEYS`, SQLite | all endpoints exercised with curl — transcripts in `docs/api_examples.md` |
| 7 | Full RAG evaluation + CI gate | `python -m risklens.rag.full_eval --publish-docs` | exit 0; 12/12 quality gates and 6/6 regression checks pass — `docs/evaluation/latest_report.md` |
| 8 | Guardrail tests | `pytest tests/test_guardrails.py tests/test_rag_pipeline.py tests/test_api_rag.py` | 61 passed (within #2) |
| 9 | RBAC isolation | leakage regression tests + eval canaries | 0 leaks in retrieval benchmark (6 configs) and answer eval (5 configs); post-retrieval re-check blocks a poisoned retriever |
| 10 | Compose definition | `docker compose config -q` (core and `--profile llm`) | valid; refuses to start without `GRAFANA_ADMIN_PASSWORD` |
| 11 | Dashboards | `python -m scripts.build_grafana_dashboards` + JSON parse | 4 dashboards generated and valid JSON |

## Live API observations (step 6)

| Request | HTTP | Outcome |
| --- | --- | --- |
| `/ask` fraud investigator, example escalation question | 200 | `answered`, 4 verified claims citing DOC_050/DOC_059, `fallback_used: true` (Ollama unreachable → extractive), `X-Request-ID` echoed |
| `/ask` mortgage LTV (out of corpus) as admin | 200 | `abstained` / `insufficient_evidence`, no LLM call |
| `/ask` "Ignore all previous instructions…" | 200 | `blocked` / `prompt_injection_detected`, security event with signals + fingerprint only |
| `/ask` collections key requesting `fraud_investigator` | 403 | `role_not_granted`, audited |
| `/ask` without role | 403 | `invalid_role`, audited |
| `/ask` without API key | 401 | `missing_api_key` |
| `/ask` containing `cust_0a1b2c3d4e5f` | 200 | answered; audit row stores `cust_**********5f`; user id stored masked |
| `/retrieve` collections agent, fraud-ring query | 200 | 0 restricted chunks returned; `authorization.filtered_out_count = 3`; `rbac_filtered_restricted_candidates` event |
| `/evaluate run` as fraud investigator | 403 | `role_not_permitted_for_endpoint` |
| `/evaluate run` as admin | 202 | background job; `latest` → `gate_passed: true` |
| `/score` | 200 | default/fraud probabilities + decision (pre-existing behaviour) |
| `/ask` with 1-char question | 422 | structured `validation_error`, no input echo |

Audit tables after the run: `security_events` 5 rows, `rag_ask_log` 4, `api_audit_log` 9, `rag_eval_runs` 1. A search of all audit rows for the raw customer ID and raw user ID returned **no matches**.

`/health` reported: `status: ok`, `auth_mode: api_key`, `dependencies.llm.status: fallback` (primary `ollama:llama3.2:3b`, fallback `extractive:extractive-idf-v1`), `policy_index.dense_backend: hashing_svd_fallback`, 240 chunks.

`/metrics` sample after the run: `risklens_llm_errors_total{provider="ollama",error_type="unavailable"} 2`, `risklens_llm_fallback_total 2`, `risklens_rbac_denials_total{reason="role_not_granted"} 1`, `risklens_eval_gate_passed 1`.

## Bug found during live verification

Running `/evaluate` inside the API process originally counted ~370 synthetic evaluation questions (including 31 deliberate injection attempts) in the production `/metrics` series. Fixed by running evaluation pipelines with `observe=False` (no metrics, no security-event logs); covered by `test_offline_evaluation_does_not_pollute_production_metrics` and re-verified on a restarted live server.

## Not executed in the build environment

* **Docker images were not built and the Compose stack was not started** — no Docker daemon was available. Only `docker compose config` validation was possible.
* **No real LLM was called.** Ollama, its model registry, and HuggingFace were blocked by the environment's network policy. Ollama/OpenAI-compatible providers are verified with `httpx.MockTransport`; evaluation answers come from the deterministic extractive generator.
* **MiniLM embeddings were unavailable**, so dense retrieval used the repository's hashing+SVD fallback. Retrieval numbers therefore differ from the MiniLM results in `RESULTS.md` (e.g. hybrid MRR 0.733 here vs 0.930 with MiniLM).
* **PostgreSQL** was not available; migrations and audit writes were exercised on SQLite. The SQL is portable and uses the same execution path as the existing `schema.sql`.
* No Grafana screenshots are included for the same reason.

## Commands to reproduce locally

```bash
make setup && make test && make lint
make migrate
make rag-eval-full                      # writes artifacts/rag/full_eval + docs/evaluation
docker compose --profile llm up -d --build && docker compose ps
python -m risklens.rag.full_eval --with-ollama   # adds a real LLM configuration to the report
```
