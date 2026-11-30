"""Tests for Prefect orchestration flows (nightly refresh, training+RAG, monitoring)."""

from __future__ import annotations

from pathlib import Path

from risklens.orchestration.flows import (
    monitoring_flow,
    nightly_feature_and_embedding_flow,
    training_evaluation_registry_flow,
)


def test_prefect_flows_end_to_end(
    small_dataset_dir: Path,
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "prefect_home"))
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    db_url = f"sqlite:///{(tmp_path / 'orch.db').as_posix()}"
    mlflow_uri = f"sqlite:///{(tmp_path / 'mlflow_orch.db').as_posix()}"

    nightly_out = nightly_feature_and_embedding_flow(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=db_url,
        embedding_epochs=2,
    )
    assert nightly_out["validation"]["total_quarantined"] >= 15
    assert nightly_out["graph"]["detected_rings_count"] >= 2
    assert Path(nightly_out["embeddings"]["entity_embeddings"]["faiss_path"]).exists()

    train_out = training_evaluation_registry_flow(
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        tracking_uri=mlflow_uri,
        min_hybrid_recall5=0.80,
    )
    assert train_out["models"]["default"]["registry_stage"] in {"Staging", "Production"}
    assert train_out["models"]["fraud"]["model_name"] == "fraud_lgbm_with_graph"
    assert train_out["rag_eval"]["gate_passed"] is True

    mon_out = monitoring_flow(
        features_path=proc_dir / "features_with_graph.parquet",
        artifact_dir=art_dir,
    )
    assert mon_out["drifted_batch_alert"] is True
    assert Path(mon_out["report_html"]).exists()
