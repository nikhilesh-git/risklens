"""Versioned FAISS indexing, batch refresh, and lineage tracking for RiskLens embeddings."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch  # isort: skip  # Load torch OpenMP runtime before faiss on Windows
import faiss  # isort: skip

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)
import numpy as np
import pandas as pd

from risklens.config import get_settings
from risklens.embeddings.entity_autoencoder import train_entity_embeddings
from risklens.embeddings.text_embeddings import TextEmbedder
from risklens.logging_utils import get_logger

logger = get_logger(__name__)


def _compute_source_hash(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        if p.exists():
            stat = p.stat()
            h.update(f"{p.name}:{stat.st_size}".encode("utf-8"))
            with p.open("rb") as f:
                h.update(f.read(65536))
    return h.hexdigest()[:16]


def build_faiss_ip_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """Build an inner-product FAISS index (cosine similarity on L2-normalized vectors)."""
    vecs = np.ascontiguousarray(vectors, dtype=np.float32)
    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def run_embeddings_refresh(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    version: str | None = None,
    epochs: int = 5,
    prefer_pretrained_text: bool = True,
) -> dict[str, Any]:
    """Generate CRM text embeddings + PyTorch entity embeddings, build FAISS indexes, and log lineage."""
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    emb_root = (artifact_dir or settings.resolved_artifact_dir) / "embeddings"
    ver = version or datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")
    ver_dir = emb_root / ver
    ver_dir.mkdir(parents=True, exist_ok=True)

    cust_path = proc_dir / "customers.parquet"
    tx_path = proc_dir / "transactions.parquet"
    crm_path = proc_dir / "crm_collections.parquet"

    customers_df = pd.read_parquet(cust_path)
    transactions_df = pd.read_parquet(tx_path)
    crm_df = pd.read_parquet(crm_path)

    source_hash = _compute_source_hash([cust_path, tx_path, crm_path])

    # 1. CRM text embeddings + FAISS index
    embedder = TextEmbedder(prefer_pretrained=prefer_pretrained_text, local_files_only=True)
    crm_texts = crm_df["agent_note"].astype(str).tolist()
    crm_res = embedder.encode(crm_texts)
    crm_index = build_faiss_ip_index(crm_res.vectors)
    faiss.write_index(crm_index, str(ver_dir / "crm_notes.faiss"))
    crm_df[["record_id", "customer_id", "collections_stage", "agent_note"]].to_parquet(
        ver_dir / "crm_id_map.parquet", index=False
    )

    # 2. PyTorch behavioral entity embeddings + FAISS index
    entity_out = train_entity_embeddings(
        customers_df=customers_df,
        transactions_df=transactions_df,
        embedding_dim=32,
        epochs=epochs,
        seed=settings.seed,
    )
    entity_index = build_faiss_ip_index(entity_out.embeddings)
    faiss.write_index(entity_index, str(ver_dir / "entity_embeddings.faiss"))
    pd.DataFrame({"customer_id": entity_out.customer_ids}).to_parquet(
        ver_dir / "entity_id_map.parquet", index=False
    )
    np.save(ver_dir / "entity_vectors.npy", entity_out.embeddings)
    torch.save(entity_out.model_state_dict, ver_dir / "entity_autoencoder.pt")

    lineage = {
        "embedding_version": ver,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_data_hash": source_hash,
        "crm_embeddings": {
            "model_name": crm_res.model_name,
            "backend": crm_res.backend,
            "vector_dim": crm_res.dim,
            "num_vectors": int(len(crm_df)),
            "faiss_path": str(ver_dir / "crm_notes.faiss"),
        },
        "entity_embeddings": {
            "model_version": f"EntityBehaviorAutoencoder-{ver}",
            "architecture": "MultiModalEmbeddingAutoencoder(dim=32)",
            "epochs": entity_out.epochs,
            "final_loss": entity_out.final_loss,
            "vector_dim": entity_out.embedding_dim,
            "num_vectors": int(len(entity_out.customer_ids)),
            "faiss_path": str(ver_dir / "entity_embeddings.faiss"),
        },
    }
    (ver_dir / "lineage.json").write_text(json.dumps(lineage, indent=2), encoding="utf-8")
    (emb_root / "latest.json").write_text(
        json.dumps({"latest_version": ver, "version_dir": str(ver_dir), **lineage}, indent=2),
        encoding="utf-8",
    )
    logger.info("Embeddings batch refresh complete", extra={"extra_fields": lineage})
    return lineage


def query_similar_customers(
    customer_id: str,
    emb_root: Path,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Query nearest neighbor customers in the latest PyTorch entity embedding FAISS index."""
    latest = json.loads((emb_root / "latest.json").read_text(encoding="utf-8"))
    ver_dir = Path(latest["version_dir"])
    id_map = pd.read_parquet(ver_dir / "entity_id_map.parquet")
    vecs = np.load(ver_dir / "entity_vectors.npy")
    index = faiss.read_index(str(ver_dir / "entity_embeddings.faiss"))

    matches = id_map.index[id_map["customer_id"] == customer_id].tolist()
    if not matches:
        return []
    q_vec = vecs[matches[0] : matches[0] + 1].astype(np.float32)
    faiss.normalize_L2(q_vec)
    scores, indices = index.search(q_vec, min(top_k, len(id_map)))
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append(
                {
                    "customer_id": str(id_map.iloc[idx]["customer_id"]),
                    "similarity": round(float(score), 5),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiskLens embeddings batch refresh.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    res = run_embeddings_refresh(
        processed_dir=args.processed_dir,
        artifact_dir=args.artifact_dir,
        version=args.version,
        epochs=args.epochs,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
