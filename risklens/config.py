"""Centralized configuration for RiskLens."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RISKLENS_DATA_DIR", "data/raw"))
    )
    processed_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RISKLENS_PROCESSED_DIR", "data/processed"))
    )
    artifact_dir: Path = field(
        default_factory=lambda: Path(os.getenv("RISKLENS_ARTIFACT_DIR", "artifacts"))
    )
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "RISKLENS_DATABASE_URL", "sqlite:///artifacts/risklens.db"
        )
    )
    mlflow_tracking_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    )
    seed: int = field(default_factory=lambda: int(os.getenv("RISKLENS_SEED", "42")))
    n_customers: int = field(
        default_factory=lambda: int(os.getenv("RISKLENS_N_CUSTOMERS", "200000"))
    )
    hash_salt: str = field(
        default_factory=lambda: os.getenv("RISKLENS_HASH_SALT", "risklens-dev-salt")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:3b"))

    def resolve_path(self, path: Path) -> Path:
        """Resolve a possibly relative path against the project root."""
        return path if path.is_absolute() else (self.project_root / path)

    @property
    def resolved_data_dir(self) -> Path:
        return self.resolve_path(self.data_dir)

    @property
    def resolved_processed_dir(self) -> Path:
        return self.resolve_path(self.processed_dir)

    @property
    def resolved_artifact_dir(self) -> Path:
        return self.resolve_path(self.artifact_dir)


def get_settings() -> Settings:
    """Return a fresh Settings snapshot reflecting current environment variables."""
    return Settings()
