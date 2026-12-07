.PHONY: setup generate-data load-db validate features train graph embeddings rag-eval rag-eval-full eval-gate migrate dashboards monitor serve e2e test test-guardrails lint up up-llm down down-volumes

PYTHON ?= python
N_CUSTOMERS ?= 200000
SEED ?= 42

setup:
	$(PYTHON) -m pip install -e ".[dev]"

generate-data:
	$(PYTHON) -m data.generate_synthetic --n-customers $(N_CUSTOMERS) --seed $(SEED)

load-db:
	$(PYTHON) -m data.load_postgres

validate:
	$(PYTHON) -m risklens.validation.quarantine

features:
	$(PYTHON) -m risklens.features.doc_generator
	$(PYTHON) -m risklens.features.sql_features

graph:
	$(PYTHON) -m risklens.graph.fraud_rings

train:
	$(PYTHON) -m risklens.models.train

embeddings:
	$(PYTHON) -m risklens.embeddings.indexer

rag-eval:
	$(PYTHON) -m risklens.rag.evaluate

# Retrieval + answer evaluation + guardrail stress test; writes artifacts/rag/full_eval/
rag-eval-full:
	$(PYTHON) -m risklens.rag.full_eval --publish-docs

# CI gate: non-zero exit if any quality threshold or regression check fails
eval-gate:
	$(PYTHON) -m risklens.rag.full_eval

migrate:
	$(PYTHON) -m risklens.migrations

dashboards:
	$(PYTHON) -m scripts.build_grafana_dashboards

monitor:
	$(PYTHON) -m risklens.monitoring.drift

serve:
	uvicorn risklens.api.app:app --host 0.0.0.0 --port 8000

e2e:
	$(PYTHON) -m scripts.run_e2e --n-customers $(N_CUSTOMERS) --seed $(SEED)

test:
	pytest -v

test-guardrails:
	pytest -v tests/test_guardrails.py tests/test_rag_pipeline.py tests/test_api_rag.py

lint:
	ruff check risklens data tests scripts
	black --check risklens data tests scripts
	mypy risklens

up:
	docker compose up -d --build

up-llm:
	docker compose --profile llm up -d --build

down:
	docker compose --profile llm down

down-volumes:
	docker compose --profile llm down -v
