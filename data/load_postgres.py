"""Load generated synthetic datasets into PostgreSQL (or configured SQLAlchemy DB)."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from risklens.config import get_settings
from risklens.db import ensure_schema, get_engine, is_postgres, write_dataframe
from risklens.logging_utils import get_logger

logger = get_logger(__name__)

TABLES = [
    "customers",
    "transactions",
    "credit_bureau_snapshots",
    "crm_collections",
    "loan_applications",
    "policy_documents",
]


def _copy_postgres(df: pd.DataFrame, table_name: str, engine) -> int:
    """Fast bulk COPY into PostgreSQL using psycopg3 copy protocol."""
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="\\N")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE TABLE {table_name} RESTART IDENTITY CASCADE"))
        raw_conn = conn.connection
        with raw_conn.cursor() as cur:
            with cur.copy(
                f"COPY {table_name} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '\\N')"
            ) as copy:
                copy.write(buf.getvalue())
    return len(df)


def load_all_tables(
    data_dir: Path | None = None,
    database_url: str | None = None,
) -> dict[str, int]:
    """Ensure schema exists and load all synthetic Parquet tables into SQL."""
    settings = get_settings()
    src_dir = data_dir or settings.resolved_data_dir
    engine = get_engine(database_url)
    ensure_schema(engine)

    counts: dict[str, int] = {}
    for table in TABLES:
        parquet_path = src_dir / f"{table}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Missing generated file: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        if is_postgres(engine):
            n_rows = _copy_postgres(df, table, engine)
        else:
            n_rows = write_dataframe(df, table, engine, if_exists="replace")
        counts[table] = n_rows
        logger.info(
            "Loaded table into database",
            extra={
                "extra_fields": {"table": table, "rows": n_rows, "dialect": engine.dialect.name}
            },
        )

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Load RiskLens synthetic data into SQL.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--database-url", type=str, default=None)
    args = parser.parse_args()
    counts = load_all_tables(data_dir=args.data_dir, database_url=args.database_url)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
