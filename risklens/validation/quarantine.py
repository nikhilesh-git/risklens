"""Validation & quarantine pipeline for RiskLens raw tables."""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.errors as pa_errors

from risklens.config import get_settings
from risklens.db import ensure_schema, get_engine, write_dataframe
from risklens.logging_utils import get_logger
from risklens.validation.profiler import profile_dataframe, write_profile_report
from risklens.validation.schemas import TABLE_SCHEMAS

logger = get_logger(__name__)


def validate_and_quarantine_table(
    df: pd.DataFrame,
    table_name: str,
    run_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate a DataFrame against its Pandera schema, quarantining bad or duplicate rows."""
    schema, pk_col = TABLE_SCHEMAS[table_name]
    failure_reasons: dict[int, list[str]] = {}

    # 1. Explicitly track duplicate primary keys (keep='last' marks duplicates or keep='first'?)
    # Keeping neither duplicate copy or keeping first and quarantining subsequent duplicates:
    # We quarantine duplicate copies beyond the first occurrence AND any row failing schema checks.
    dup_mask = df[pk_col].duplicated(keep="first")
    for idx in df.index[dup_mask]:
        failure_reasons.setdefault(int(idx), []).append(f"duplicate:{pk_col}")

    # 2. Run Pandera schema validation lazily on the table (excluding unique check handled above or all)
    try:
        schema.validate(df, lazy=True)
    except pa_errors.SchemaErrors as exc:
        fc = exc.failure_cases
        if "index" in fc.columns:
            for _, row in fc.iterrows():
                row_idx = row["index"]
                if pd.isna(row_idx):
                    continue
                try:
                    idx_int = int(row_idx)
                except (TypeError, ValueError):
                    continue
                col_name = row.get("column", "schema")
                check_name = row.get("check", "check_failed")
                failure_reasons.setdefault(idx_int, []).append(f"{col_name}:{check_name}")

    bad_indices = sorted(failure_reasons.keys())
    bad_mask = df.index.isin(bad_indices)
    clean_df = df.loc[~bad_mask].copy().reset_index(drop=True)
    bad_df = df.loc[bad_mask].copy()

    now_iso = datetime.now(UTC).isoformat()
    quarantine_records = pd.DataFrame(
        {
            "run_id": run_id,
            "source_table": table_name,
            "record_key": bad_df[pk_col].astype(str).tolist(),
            "failure_reason": [
                "; ".join(sorted(set(failure_reasons[int(i)]))) for i in bad_df.index
            ],
            "raw_payload": bad_df.astype(str).to_dict(orient="records") if len(bad_df) else [],
            "quarantined_at": now_iso,
        }
    )
    if len(quarantine_records) > 0:
        quarantine_records["raw_payload"] = quarantine_records["raw_payload"].apply(
            lambda d: json.dumps(d)
        )

    # Re-validate clean_df strictly so we guarantee zero schema violations remain
    if len(clean_df) > 0:
        clean_df = schema.validate(clean_df, lazy=False)

    summary = {
        "table": table_name,
        "input_rows": int(len(df)),
        "clean_rows": int(len(clean_df)),
        "quarantined_rows": int(len(quarantine_records)),
    }
    return clean_df, quarantine_records, summary


def run_validation_pipeline(
    data_dir: Path | None = None,
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Validate, profile, and quarantine all generated tables."""
    settings = get_settings()
    src_dir = data_dir or settings.resolved_data_dir
    out_dir = processed_dir or settings.resolved_processed_dir
    art_dir = (artifact_dir or settings.resolved_artifact_dir) / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"val_{uuid.uuid4().hex[:10]}"
    profiles: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    all_quarantined: list[pd.DataFrame] = []

    for table_name in TABLE_SCHEMAS:
        raw_path = src_dir / f"{table_name}.parquet"
        if not raw_path.exists():
            raise FileNotFoundError(f"Raw table missing: {raw_path}")
        df = pd.read_parquet(raw_path)
        profiles.append(profile_dataframe(df, table_name))

        clean_df, q_df, summary = validate_and_quarantine_table(df, table_name, run_id)
        clean_df.to_parquet(out_dir / f"{table_name}.parquet", index=False)
        if len(q_df) > 0:
            q_df.to_parquet(out_dir / f"quarantine_{table_name}.parquet", index=False)
            all_quarantined.append(q_df)

        summaries.append(summary)
        logger.info("Validated table", extra={"extra_fields": {"run_id": run_id, **summary}})

    # Persist quarantine log to SQL database
    engine = get_engine(database_url)
    ensure_schema(engine)
    if all_quarantined:
        combined_q = pd.concat(all_quarantined, ignore_index=True)
        write_dataframe(combined_q, "validation_quarantine", engine, if_exists="append")

    json_profile, md_profile = write_profile_report(profiles, art_dir)
    result = {
        "run_id": run_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "tables": summaries,
        "total_quarantined": sum(s["quarantined_rows"] for s in summaries),
        "profile_json": str(json_profile),
        "profile_md": str(md_profile),
    }
    (art_dir / "validation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiskLens data validation and profiling.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--database-url", type=str, default=None)
    args = parser.parse_args()
    summary = run_validation_pipeline(
        data_dir=args.data_dir,
        processed_dir=args.processed_dir,
        artifact_dir=args.artifact_dir,
        database_url=args.database_url,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
