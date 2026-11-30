"""Shared pytest fixtures for RiskLens."""

from __future__ import annotations

from pathlib import Path

import pytest

from data.generate_synthetic import generate_synthetic_dataset


@pytest.fixture(scope="session")
def small_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a reproducible small synthetic dataset for fast tests."""
    out_dir = tmp_path_factory.mktemp("risklens_data")
    generate_synthetic_dataset(n_customers=1000, seed=42, output_dir=out_dir)
    return out_dir
