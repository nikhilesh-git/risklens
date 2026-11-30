.PHONY: setup generate-data load-db validate features train graph embeddings rag-eval monitor serve e2e test lint up down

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

monitor:
	$(PYTHON) -m risklens.monitoring.drift

serve:
	uvicorn risklens.api.app:app --host 0.0.0.0 --port 8000

e2e:
	$(PYTHON) -m scripts.run_e2e --n-customers $(N_CUSTOMERS) --seed $(SEED)

test:
	pytest -v

lint:
	ruff check risklens data tests scripts
	black --check risklens data tests scripts
	mypy risklens

up:
	docker compose up -d --build

down:
	docker compose down -v
