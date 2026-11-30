"""Tests for CRM text embeddings, PyTorch entity autoencoder, FAISS index, and lineage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from risklens.embeddings.indexer import query_similar_customers, run_embeddings_refresh
from risklens.validation.quarantine import run_validation_pipeline


def test_embeddings_refresh_and_faiss_lineage(
    small_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    proc_dir = tmp_path / "proc"
    art_dir = tmp_path / "art"
    run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        database_url=f"sqlite:///{(tmp_path / 'emb.db').as_posix()}",
    )

    lineage_v1 = run_embeddings_refresh(
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        version="v1_test",
        epochs=3,
    )
    assert lineage_v1["embedding_version"] == "v1_test"
    assert len(lineage_v1["source_data_hash"]) == 16
    assert lineage_v1["entity_embeddings"]["vector_dim"] == 32
    assert Path(lineage_v1["crm_embeddings"]["faiss_path"]).exists()
    assert Path(lineage_v1["entity_embeddings"]["faiss_path"]).exists()

    # Check normalization & FAISS nearest-neighbor retrieval
    emb_root = art_dir / "embeddings"
    vecs = np.load(emb_root / "v1_test" / "entity_vectors.npy")
    norms = np.linalg.norm(vecs, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    cust_df = pd.read_parquet(proc_dir / "customers.parquet")
    sample_cid = str(cust_df.iloc[0]["customer_id"])
    neighbors = query_similar_customers(sample_cid, emb_root=emb_root, top_k=3)
    assert len(neighbors) == 3
    assert neighbors[0]["customer_id"] == sample_cid
    assert neighbors[0]["similarity"] >= 0.99

    # Batch refresh creates a new version while preserving v1
    lineage_v2 = run_embeddings_refresh(
        processed_dir=proc_dir,
        artifact_dir=art_dir,
        version="v2_test",
        epochs=2,
    )
    assert lineage_v2["embedding_version"] == "v2_test"
    assert (emb_root / "v1_test" / "lineage.json").exists()
    assert (emb_root / "v2_test" / "lineage.json").exists()
