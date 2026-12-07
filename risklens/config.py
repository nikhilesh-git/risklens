"""Centralized configuration for RiskLens."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("RISKLENS_DATA_DIR", "data/raw")))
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

    # --- LLM answer generation -------------------------------------------------
    # Primary provider: "ollama" (local, default), "openai_compatible", or "extractive".
    llm_provider: str = field(default_factory=lambda: os.getenv("RISKLENS_LLM_PROVIDER", "ollama"))
    # Fallback used when the primary provider is unreachable/times out ("" disables fallback).
    llm_fallback_provider: str = field(
        default_factory=lambda: os.getenv("RISKLENS_LLM_FALLBACK_PROVIDER", "extractive")
    )
    llm_timeout_s: float = field(
        default_factory=lambda: float(os.getenv("RISKLENS_LLM_TIMEOUT_S", "60"))
    )
    llm_max_tokens: int = field(
        default_factory=lambda: int(os.getenv("RISKLENS_LLM_MAX_TOKENS", "600"))
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("RISKLENS_LLM_TEMPERATURE", "0.0"))
    )
    # Optional OpenAI-compatible endpoint (vLLM, LM Studio, hosted APIs). Key only from env.
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("RISKLENS_OPENAI_BASE_URL", "http://localhost:8001/v1")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("RISKLENS_OPENAI_MODEL", "gpt-4o-mini")
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("RISKLENS_OPENAI_API_KEY", ""))

    # --- RAG answer pipeline -----------------------------------------------------
    rag_top_k: int = field(default_factory=lambda: int(os.getenv("RISKLENS_RAG_TOP_K", "5")))
    rag_max_context_chunks: int = field(
        default_factory=lambda: int(os.getenv("RISKLENS_RAG_MAX_CONTEXT_CHUNKS", "4"))
    )
    rag_max_context_chars: int = field(
        default_factory=lambda: int(os.getenv("RISKLENS_RAG_MAX_CONTEXT_CHARS", "4000"))
    )
    # Minimum fraction of query content terms present in the best authorized chunk
    # before the LLM is called at all (evidence sufficiency check).
    rag_min_query_coverage: float = field(
        default_factory=lambda: float(os.getenv("RISKLENS_RAG_MIN_QUERY_COVERAGE", "0.25"))
    )
    # Minimum fraction of answer claims that must be supported by cited context.
    rag_min_groundedness: float = field(
        default_factory=lambda: float(os.getenv("RISKLENS_RAG_MIN_GROUNDEDNESS", "0.6"))
    )
    rag_cache_size: int = field(
        default_factory=lambda: int(os.getenv("RISKLENS_RAG_CACHE_SIZE", "512"))
    )
    injection_block_threshold: float = field(
        default_factory=lambda: float(os.getenv("RISKLENS_INJECTION_BLOCK_THRESHOLD", "0.5"))
    )

    # --- API authentication ------------------------------------------------------
    # JSON mapping of API key -> {"user_id": str, "roles": [str, ...]}. Never hardcoded.
    # When empty, the API runs in "dev_header" mode (identity asserted by request fields)
    # which is only suitable for local development and tests.
    api_keys_json: str = field(default_factory=lambda: os.getenv("RISKLENS_API_KEYS", ""))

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
