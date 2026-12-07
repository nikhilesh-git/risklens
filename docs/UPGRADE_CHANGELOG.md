# Upgrade Changelog — Guarded, Evaluated Financial RAG (v0.2.0)

Base commit: `81fae52` (main). Changes are uncommitted in the delivered working tree, so `git status` / `git diff` show exactly what changed.

## Behaviour changes to existing functionality
* **RBAC is stricter**: unknown/empty roles now get no access (previously silently mapped to `public_internal`). All existing tests pass unchanged.
* `/retrieve`: same request schema and response fields, plus `ranking` and `authorization` blocks; audit rows now store a masked query; optional API-key auth (dev mode keeps the old behaviour).
* `/health`: same fields, plus `dependencies`, `auth_mode`, `policy_source`. If `policy_documents.parquet` is missing, the 60 synthetic SOPs are generated in-process so `/ask` and `/retrieve` work on a fresh deployment.
* `ensure_schema()` now also applies pending `sql/migrations/`.
* `DocumentChunk` gained an optional `effective_date` field (default `""`).

## New
| Area | Files |
| --- | --- |
| LLM providers | `risklens/llm/{base,ollama,openai_compatible,extractive,factory,testing}.py` |
| Answer pipeline | `risklens/rag/{pipeline,grounding,context,query_processing,text_utils}.py`, `query_glossary.yaml`, prompt v2.0 in `prompts.py` |
| Guardrails | `risklens/guardrails/{injection,pii,rbac,events}.py`, `injection_exemplars.yaml`, `sensitive_data.yaml` |
| Evaluation | `risklens/rag/{qa_eval_set,answer_eval,full_eval}.py`, `quality_gates.yaml`; extra retrieval metrics in `evaluate.py`; `docs/evaluation/` |
| API | `/ask`, `/evaluate`, `/metrics`; `risklens/api/auth.py`; correlation-ID middleware; structured errors; new schemas and audit writers |
| Persistence | `risklens/migrations.py`, `sql/migrations/0001_rag_guardrails.sql` (`security_events`, `rag_ask_log`, `rag_eval_runs`) |
| Observability | `risklens/monitoring/metrics.py`, `monitoring/prometheus/*`, `monitoring/grafana/*`, `scripts/build_grafana_dashboards.py` |
| Deployment | `docker-compose.yml` (migrate, ollama + pull under `llm` profile, prometheus, grafana, health checks, ordering), `.env.example`, `Makefile`, CI eval gate |
| Tests | `tests/test_{guardrails,llm_providers,rag_pipeline,api_rag,rag_eval}.py` (77 tests) |
| Docs | `README.md`, `docs/{api_examples,interview_guide,verification,UPGRADE_CHANGELOG}.md`, `docs/runbook.md` |

## Dependencies
Added `prometheus-client`. Everything else reuses existing dependencies (`httpx`, `scikit-learn`, `pydantic`, `pyyaml`).
