"""Shared pytest fixtures for RiskLens."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# Deterministic, offline generation for the standard suite: no LLM service or API key needed.
os.environ.setdefault("RISKLENS_LLM_PROVIDER", "extractive")
os.environ.setdefault("RISKLENS_LLM_FALLBACK_PROVIDER", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Pre-load torch and faiss before pytest's assertion rewriter hooks importlib on Windows
try:
    import torch  # isort: skip  # noqa: F401
    import faiss  # isort: skip  # noqa: F401
except Exception:
    pass

import pytest

from data.generate_synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def small_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a reproducible small synthetic dataset for fast tests."""
    out_dir = tmp_path_factory.mktemp("risklens_data")
    generate_synthetic_dataset(n_customers=1000, seed=42, output_dir=out_dir)
    return out_dir
