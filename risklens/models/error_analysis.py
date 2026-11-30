"""Segmented error analysis report generator for credit and fraud models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from risklens.models.metrics import evaluate_predictions


def generate_error_analysis(
    test_df: pd.DataFrame,
    y_prob: np.ndarray,
    target_col: str,
    output_dir: Path,
    model_name: str,
    review_budget_frac: float = 0.05,
) -> dict[str, Any]:
    """Slice model performance and failure modes across key lending/fraud segments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = test_df.copy()
    df["_prob"] = y_prob
    df["_y"] = df[target_col].astype(int)

    # Threshold calibrated to the operational review budget
    k = max(1, int(round(len(df) * review_budget_frac)))
    cutoff = float(np.sort(y_prob)[-k]) if len(y_prob) > 0 else 0.5
    df["_pred"] = (df["_prob"] >= cutoff).astype(int)
    df["_fp"] = ((df["_pred"] == 1) & (df["_y"] == 0)).astype(int)
    df["_fn"] = ((df["_pred"] == 0) & (df["_y"] == 1)).astype(int)

    # Define interpretable risk segments
    df["credit_score_band"] = pd.cut(
        df["credit_score"],
        bins=[0, 600, 680, 900],
        labels=["subprime_<600", "near_prime_600_680", "prime_680+"],
    ).astype(str)
    df["income_tier"] = pd.cut(
        df["income_annual"],
        bins=[0, 45000, 85000, 1e9],
        labels=["low_<45k", "mid_45k_85k", "high_85k+"],
    ).astype(str)
    df["tx_activity_bucket"] = np.where(df["tx_count_90d"] <= 1, "thin_tx_0_1", "active_tx_2+")

    segment_cols = ["credit_score_band", "income_tier", "tx_activity_bucket", "loan_term_months"]
    segment_reports: list[dict[str, Any]] = []

    for seg_col in segment_cols:
        for seg_val, grp in df.groupby(seg_col, observed=True):
            if len(grp) < 10:
                continue
            m = evaluate_predictions(
                grp["_y"].to_numpy(),
                grp["_prob"].to_numpy(),
                review_budget_frac=review_budget_frac,
            )
            segment_reports.append(
                {
                    "segment_dim": seg_col,
                    "segment_value": str(seg_val),
                    "count": int(len(grp)),
                    "positive_rate": m["positive_rate"],
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "false_positive_rate": round(float(grp["_fp"].mean()), 5),
                    "false_negative_rate": round(float(grp["_fn"].mean()), 5),
                }
            )

    # Identify weakest AUC segments
    sorted_weak = sorted(segment_reports, key=lambda r: r["roc_auc"])[:3]

    report = {
        "model_name": model_name,
        "target_col": target_col,
        "review_budget_cutoff": round(cutoff, 5),
        "weakest_segments": sorted_weak,
        "segments": segment_reports,
    }

    json_path = output_dir / f"error_analysis_{model_name}.json"
    md_path = output_dir / f"error_analysis_{model_name}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        f"# Error Analysis Report: `{model_name}` (`{target_col}`)",
        "",
        f"Operational threshold at top {review_budget_frac:.0%} review budget: `{cutoff:.4f}`",
        "",
        "## Weakest Segments (Lowest ROC-AUC)",
        "",
        "| Segment | Value | Count | Positive Rate | ROC-AUC | PR-AUC | FP Rate | FN Rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted_weak:
        lines.append(
            f"| `{row['segment_dim']}` | `{row['segment_value']}` | {row['count']} | "
            f"{row['positive_rate']:.2%} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
            f"{row['false_positive_rate']:.2%} | {row['false_negative_rate']:.2%} |"
        )
    lines.extend(
        [
            "",
            "## Full Segment Breakdown",
            "",
            "| Segment | Value | Count | Positive Rate | ROC-AUC | PR-AUC | FP Rate | FN Rate |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in segment_reports:
        lines.append(
            f"| `{row['segment_dim']}` | `{row['segment_value']}` | {row['count']} | "
            f"{row['positive_rate']:.2%} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
            f"{row['false_positive_rate']:.2%} | {row['false_negative_rate']:.2%} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return report
