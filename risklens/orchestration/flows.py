"""Prefect flows for nightly feature/embedding refresh, training/registry, and monitoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from prefect import flow, task

from risklens.config import get_settings
from risklens.embeddings.indexer import run_embeddings_refresh
from risklens.features.doc_generator import generate_feature_notes
from risklens.features.sql_features import compute_features_sql
from risklens.graph.fraud_rings import run_graph_pipeline
from risklens.logging_utils import get_logger
from risklens.models.train import train_all_models
from risklens.monitoring.drift import run_monitoring_pipeline
from risklens.rag.evaluate import run_rag_evaluation
from risklens.validation.quarantine import run_validation_pipeline

logger = get_logger("risklens.orchestration")


@task(name="validate-and-quarantine", retries=2, retry_delay_seconds=5)
def validate_and_quarantine_task(
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    logger.info("Starting validation and quarantine task")
    return run_validation_pipeline(
        data_dir=data_dir,
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        database_url=database_url,
    )


@task(name="compute-point-in-time-features", retries=2, retry_delay_seconds=5)
def compute_features_task(
    processed_dir: Path | None = None,
    database_url: str | None = None,
) -> str:
    logger.info("Generating feature notes and SQL point-in-time features")
    generate_feature_notes()
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    out_path = proc_dir / "features.parquet"
    compute_features_sql(
        database_url=database_url,
        processed_dir=proc_dir,
        output_path=out_path,
        load_from_processed=True,
    )
    return str(out_path)


@task(name="compute-graph-fraud-features", retries=2, retry_delay_seconds=5)
def compute_graph_features_task(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    features_path: Path | None = None,
) -> dict[str, Any]:
    logger.info("Running NetworkX entity-resolution and fraud-ring pipeline")
    return run_graph_pipeline(
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        features_path=features_path,
    )


@task(name="refresh-embeddings-and-faiss", retries=2, retry_delay_seconds=5)
def refresh_embeddings_task(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    epochs: int = 4,
) -> dict[str, Any]:
    logger.info("Refreshing CRM text & PyTorch entity embeddings")
    return run_embeddings_refresh(
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        epochs=epochs,
    )


@task(name="train-and-register-models", retries=1, retry_delay_seconds=5)
def train_models_task(
    features_path: Path,
    artifact_dir: Path | None = None,
    tracking_uri: str | None = None,
    include_graph_features: bool = True,
) -> dict[str, Any]:
    logger.info("Training LightGBM models with leakage gate and MLflow registry")
    return train_all_models(
        features_path=features_path,
        artifact_dir=artifact_dir,
        tracking_uri=tracking_uri,
        include_graph_features=include_graph_features,
    )


@task(name="rag-offline-eval-gate", retries=1, retry_delay_seconds=5)
def rag_eval_gate_task(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    min_hybrid_recall5: float = 0.80,
) -> dict[str, Any]:
    logger.info("Running offline RAG evaluation and CI recall@5 regression gate")
    return run_rag_evaluation(
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        min_hybrid_recall5=min_hybrid_recall5,
    )


@task(name="drift-and-anomaly-monitoring", retries=2, retry_delay_seconds=5)
def run_drift_monitoring_task(
    features_path: Path | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    logger.info("Running PSI/KS drift and anomaly monitoring")
    return run_monitoring_pipeline(
        features_path=features_path,
        artifact_dir=artifact_dir,
    )


@flow(name="risklens-nightly-features-and-embeddings", log_prints=True)
def nightly_feature_and_embedding_flow(
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    database_url: str | None = None,
    embedding_epochs: int = 4,
) -> dict[str, Any]:
    """Flow (a): nightly validation, SQL features, graph ring features, and embeddings refresh."""
    val_res = validate_and_quarantine_task(
        data_dir=data_dir,
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        database_url=database_url,
    )
    feat_path_str = compute_features_task(
        processed_dir=processed_dir,
        database_url=database_url,
    )
    graph_res = compute_graph_features_task(
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        features_path=Path(feat_path_str),
    )
    emb_res = refresh_embeddings_task(
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        epochs=embedding_epochs,
    )
    return {
        "validation": val_res,
        "features_path": feat_path_str,
        "graph": graph_res,
        "embeddings": emb_res,
    }


@flow(name="risklens-training-evaluation-registry", log_prints=True)
def training_evaluation_registry_flow(
    features_path: Path | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    tracking_uri: str | None = None,
    min_hybrid_recall5: float = 0.80,
) -> dict[str, Any]:
    """Flow (b): train/eval/register LightGBM models + run RAG offline evaluation gate."""
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    fpath = features_path or (proc_dir / "features_with_graph.parquet")
    if not fpath.exists():
        fpath = proc_dir / "features.parquet"

    model_res = train_models_task(
        features_path=fpath,
        artifact_dir=artifact_dir,
        tracking_uri=tracking_uri,
        include_graph_features="with_graph" in fpath.name,
    )
    rag_res = rag_eval_gate_task(
        processed_dir=proc_dir,
        artifact_dir=artifact_dir,
        min_hybrid_recall5=min_hybrid_recall5,
    )
    return {"models": model_res, "rag_eval": rag_res}


@flow(name="risklens-monitoring", log_prints=True)
def monitoring_flow(
    features_path: Path | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Flow (c): compute PSI/KS feature & score drift and emit drift reports."""
    return run_drift_monitoring_task(features_path=features_path, artifact_dir=artifact_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiskLens Prefect orchestration flows.")
    parser.add_argument(
        "--flow",
        choices=["nightly", "train", "monitor", "all"],
        default="all",
    )
    args = parser.parse_args()
    out: dict[str, Any] = {}
    if args.flow in {"nightly", "all"}:
        out["nightly"] = nightly_feature_and_embedding_flow()
    if args.flow in {"train", "all"}:
        out["train"] = training_evaluation_registry_flow()
    if args.flow in {"monitor", "all"}:
        out["monitor"] = monitoring_flow()
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
