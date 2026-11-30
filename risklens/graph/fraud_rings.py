"""Fraud-ring graph pipeline enriching model features and logging ring summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from risklens.config import get_settings
from risklens.graph.entity_graph import extract_customer_graph_features
from risklens.logging_utils import get_logger

logger = get_logger(__name__)


def run_graph_pipeline(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    features_path: Path | None = None,
    output_features_path: Path | None = None,
) -> dict[str, Any]:
    """Compute entity-resolution graph features and join onto application features."""
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    art_dir = (artifact_dir or settings.resolved_artifact_dir) / "graph"
    art_dir.mkdir(parents=True, exist_ok=True)

    customers_df = pd.read_parquet(proc_dir / "customers.parquet")
    transactions_df = pd.read_parquet(proc_dir / "transactions.parquet")

    graph_df, rings = extract_customer_graph_features(customers_df, transactions_df)
    graph_df.to_parquet(art_dir / "customer_graph_features.parquet", index=False)
    (art_dir / "fraud_rings.json").write_text(json.dumps(rings, indent=2), encoding="utf-8")

    feat_in = features_path or (proc_dir / "features.parquet")
    feat_out = output_features_path or (proc_dir / "features_with_graph.parquet")
    if feat_in.exists():
        base_features = pd.read_parquet(feat_in)
        enriched = base_features.merge(
            graph_df.drop(columns=["resolved_entity_id"]),
            on="customer_id",
            how="left",
        )
        for col in [
            "graph_component_size",
            "graph_customer_degree",
            "graph_shared_device_count",
            "graph_shared_phone_count",
            "graph_shared_address_count",
            "graph_is_ring_member",
        ]:
            default_val = 1 if col == "graph_component_size" else 0
            enriched[col] = enriched[col].fillna(default_val).astype(int)
        enriched.to_parquet(feat_out, index=False)

    summary = {
        "total_customers": int(len(graph_df)),
        "detected_rings_count": int(len(rings)),
        "ring_members_detected": int(graph_df["graph_is_ring_member"].sum()),
        "largest_ring_size": int(rings[0]["customer_count"]) if rings else 1,
        "graph_features_path": str(art_dir / "customer_graph_features.parquet"),
        "enriched_features_path": str(feat_out) if feat_in.exists() else None,
    }
    (art_dir / "graph_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Graph fraud-ring pipeline complete", extra={"extra_fields": summary})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiskLens graph entity resolution pipeline.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run_graph_pipeline(
        processed_dir=args.processed_dir,
        artifact_dir=args.artifact_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
