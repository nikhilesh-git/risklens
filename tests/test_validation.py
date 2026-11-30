"""Tests for Pandera validation schemas, data profiling, and quarantine pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import text

from risklens.db import get_engine
from risklens.validation.quarantine import run_validation_pipeline
from risklens.validation.schemas import TABLE_SCHEMAS


def test_validation_catches_and_quarantines_bad_rows(
    small_dataset_dir: Path,
    tmp_path: Path,
) -> None:
    processed_dir = tmp_path / "processed"
    artifact_dir = tmp_path / "artifacts"
    db_url = f"sqlite:///{(tmp_path / 'val_test.db').as_posix()}"

    result = run_validation_pipeline(
        data_dir=small_dataset_dir,
        processed_dir=processed_dir,
        artifact_dir=artifact_dir,
        database_url=db_url,
    )

    assert result["total_quarantined"] >= 15
    assert (artifact_dir / "validation" / "profile_report.md").exists()
    assert (artifact_dir / "validation" / "profile_report.json").exists()

    # Verify every cleaned table strictly passes its Pandera schema
    for table_name, (schema, _) in TABLE_SCHEMAS.items():
        clean_df = pd.read_parquet(processed_dir / f"{table_name}.parquet")
        schema.validate(clean_df, lazy=False)

    # Verify quarantine records landed in SQL table
    engine = get_engine(db_url)
    with engine.connect() as conn:
        q_count = conn.execute(text("SELECT COUNT(*) FROM validation_quarantine")).scalar_one()
    assert q_count == result["total_quarantined"]
