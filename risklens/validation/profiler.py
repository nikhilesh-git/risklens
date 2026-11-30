"""Dataset profiling report generator (null rates, cardinality, distributions)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def profile_dataframe(df: pd.DataFrame, table_name: str) -> dict[str, Any]:
    """Compute column-level null rates, cardinality, and numeric/categorical distributions."""
    n_rows = len(df)
    columns_profile: dict[str, Any] = {}

    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        null_rate = round(float(null_count / n_rows), 6) if n_rows > 0 else 0.0
        cardinality = int(s.nunique(dropna=True))

        col_info: dict[str, Any] = {
            "dtype": str(s.dtype),
            "null_count": null_count,
            "null_rate": null_rate,
            "cardinality": cardinality,
        }

        if pd.api.types.is_numeric_dtype(s):
            clean_s = s.dropna().astype(float)
            if len(clean_s) > 0:
                q = np.quantile(clean_s, [0.0, 0.25, 0.5, 0.75, 0.95, 1.0])
                col_info["distribution"] = {
                    "min": round(float(q[0]), 4),
                    "p25": round(float(q[1]), 4),
                    "median": round(float(q[2]), 4),
                    "p75": round(float(q[3]), 4),
                    "p95": round(float(q[4]), 4),
                    "max": round(float(q[5]), 4),
                    "mean": round(float(clean_s.mean()), 4),
                    "std": round(float(clean_s.std(ddof=0)), 4),
                }
        else:
            top_vals = s.dropna().astype(str).value_counts().head(5).to_dict()
            col_info["top_values"] = {str(k)[:40]: int(v) for k, v in top_vals.items()}

        columns_profile[col] = col_info

    return {
        "table": table_name,
        "row_count": n_rows,
        "column_count": len(df.columns),
        "columns": columns_profile,
    }


def write_profile_report(
    profiles: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Persist profiling results as JSON and Markdown reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "profile_report.json"
    md_path = output_dir / "profile_report.md"

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "tables": profiles,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# RiskLens Data Profiling Report",
        "",
        f"Generated at: `{payload['generated_at']}`",
        "",
    ]
    for tbl in profiles:
        lines.append(
            f"## `{tbl['table']}` ({tbl['row_count']:,} rows, {tbl['column_count']} columns)"
        )
        lines.append("")
        lines.append("| Column | Dtype | Null Rate | Cardinality | Summary |")
        lines.append("| --- | --- | ---: | ---: | --- |")
        for col, info in tbl["columns"].items():
            if "distribution" in info:
                d = info["distribution"]
                summary = f"min={d['min']}, p50={d['median']}, p95={d['p95']}, max={d['max']}"
            else:
                top_items = list(info.get("top_values", {}).items())[:3]
                summary = ", ".join(f"{k} ({v})" for k, v in top_items)
            lines.append(
                f"| `{col}` | `{info['dtype']}` | {info['null_rate']:.4%} | {info['cardinality']:,} | {summary} |"
            )
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
