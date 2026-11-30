"""Local load test for RiskLens FastAPI /score and /retrieve endpoints."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from risklens.api.app import create_app
from risklens.config import get_settings


def run_api_load_test(
    n_requests: int = 100,
    database_url: str | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Measure p50/p95 latencies on /score (single & batch) and /retrieve locally."""
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    art_dir = artifact_dir or settings.resolved_artifact_dir

    app = create_app(
        database_url=database_url,
        processed_dir=proc_dir,
        artifact_dir=art_dir,
    )
    customers = pd.read_parquet(proc_dir / "customers.parquet")["customer_id"].head(50).tolist()
    queries = [
        ("underwriter", "personal loan DTI threshold and minimum credit score"),
        ("collections_agent", "30 DPD promise to pay outreach limit"),
        ("fraud_investigator", "connected component fraud ring hold code FRD"),
        ("public_internal", "PII hashing HMAC-SHA256 data retention standard"),
    ]

    score_single_ms: list[float] = []
    score_batch_ms: list[float] = []
    retrieve_ms: list[float] = []

    with TestClient(app) as client:
        # Warmup
        client.get("/health")

        for i in range(n_requests):
            cid = customers[i % len(customers)]
            t0 = time.perf_counter()
            r1 = client.post(
                "/score",
                json={
                    "application_id": f"load_s_{i}",
                    "customer_id": cid,
                    "loan_amount": 15000.0,
                    "loan_term_months": 36,
                    "ip_region": "NE",
                    "recent_tx_count_1h": 1,
                    "recent_tx_amount_1h": 120.0,
                },
            )
            r1.raise_for_status()
            score_single_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            r2 = client.post(
                "/score",
                json={
                    "items": [
                        {
                            "application_id": f"load_b_{i}_{j}",
                            "customer_id": customers[(i + j) % len(customers)],
                            "loan_amount": 10000.0,
                        }
                        for j in range(10)
                    ]
                },
            )
            r2.raise_for_status()
            score_batch_ms.append((time.perf_counter() - t1) * 1000.0)

            role, q = queries[i % len(queries)]
            t2 = time.perf_counter()
            r3 = client.post(
                "/retrieve",
                json={"query": q, "role": role, "top_k": 5, "mode": "hybrid"},
            )
            r3.raise_for_status()
            retrieve_ms.append((time.perf_counter() - t2) * 1000.0)

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        return {
            "requests": len(vals),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "mean_ms": round(float(np.mean(arr)), 2),
        }

    report = {
        "n_iterations": n_requests,
        "score_single": _stats(score_single_ms),
        "score_batch_10": _stats(score_batch_ms),
        "retrieve_hybrid": _stats(retrieve_ms),
    }
    out_path = art_dir / "api_load_test.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local FastAPI load test.")
    parser.add_argument("--n-requests", type=int, default=100)
    args = parser.parse_args()
    res = run_api_load_test(n_requests=args.n_requests)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
