"""SQL-based point-in-time feature pipeline (PostgreSQL primary, SQLite test-compatible)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from risklens.config import get_settings
from risklens.db import ensure_schema, get_engine, is_postgres, write_dataframe
from risklens.logging_utils import get_logger

logger = get_logger(__name__)


def _adapt_sql_for_sqlite(sql_query: str) -> str:
    """Translate PostgreSQL-specific timestamp casts and interval math for SQLite."""
    q = sql_query
    # Strip trailing semicolon for pandas read_sql_query
    q = q.strip().rstrip(";")

    # Handle EXTRACT(EPOCH FROM (a.application_timestamp::timestamptz - MAX(t.tx_timestamp::timestamptz))) / 86400.0
    q = re.sub(
        r"EXTRACT\s*\(\s*EPOCH\s+FROM\s*\(\s*([a-zA-Z0-9_.]+)::timestamptz\s*-\s*MAX\s*\(\s*([a-zA-Z0-9_.]+)::timestamptz\s*\)\s*\)\s*\)\s*/\s*86400\.0",
        r"(julianday(\1) - MAX(julianday(\2)))",
        q,
        flags=re.IGNORECASE,
    )
    # Replace `<expr>::timestamptz - INTERVAL 'N days'` with `(julianday(<expr>) - N.0)`
    q = re.sub(
        r"([a-zA-Z0-9_.]+)::timestamptz\s*-\s*INTERVAL\s*'(\d+)\s+days?'",
        r"(julianday(\1) - \2.0)",
        q,
        flags=re.IGNORECASE,
    )
    # Replace remaining `<expr>::timestamptz` with `julianday(<expr>)`
    q = re.sub(
        r"([a-zA-Z0-9_.]+)::timestamptz",
        r"julianday(\1)",
        q,
        flags=re.IGNORECASE,
    )
    # Replace GREATEST(x, y) with MAX(x, y) in SQLite
    q = re.sub(r"\bGREATEST\s*\(", "MAX(", q, flags=re.IGNORECASE)
    return q


def load_clean_tables_to_db(processed_dir: Path, database_url: str | None = None) -> None:
    """Load validated clean parquet tables into SQL database for feature SQL execution."""
    engine = get_engine(database_url)
    ensure_schema(engine)
    tables = [
        "customers",
        "transactions",
        "credit_bureau_snapshots",
        "crm_collections",
        "loan_applications",
    ]
    for tbl in tables:
        df = pd.read_parquet(processed_dir / f"{tbl}.parquet")
        write_dataframe(df, tbl, engine, if_exists="replace")
    with engine.begin() as conn:
        for idx_sql in [
            "CREATE INDEX IF NOT EXISTS idx_tx_cust ON transactions (customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_bur_cust ON credit_bureau_snapshots (customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_crm_cust ON crm_collections (customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_app_cust ON loan_applications (customer_id)",
        ]:
            conn.execute(text(idx_sql))


def compute_features_sql(
    database_url: str | None = None,
    processed_dir: Path | None = None,
    output_path: Path | None = None,
    load_from_processed: bool = True,
) -> pd.DataFrame:
    """Execute sql/features.sql against the configured database and return feature DataFrame."""
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    if load_from_processed:
        load_clean_tables_to_db(proc_dir, database_url=database_url)

    engine = get_engine(database_url)
    sql_path = settings.project_root / "sql" / "features.sql"
    raw_sql = sql_path.read_text(encoding="utf-8")
    query = raw_sql.strip().rstrip(";") if is_postgres(engine) else _adapt_sql_for_sqlite(raw_sql)

    with engine.connect() as conn:
        df = pd.read_sql_query(text(query), conn)

    out = output_path or (proc_dir / "features.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    logger.info(
        "Computed SQL point-in-time features",
        extra={"extra_fields": {"rows": len(df), "cols": len(df.columns), "output": str(out)}},
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute point-in-time features using SQL.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--database-url", type=str, default=None)
    parser.add_argument("--skip-load", action="store_true")
    args = parser.parse_args()
    df = compute_features_sql(
        database_url=args.database_url,
        processed_dir=args.processed_dir,
        output_path=args.output,
        load_from_processed=not args.skip_load,
    )
    print(f"Computed {len(df)} feature rows x {len(df.columns)} columns.")


if __name__ == "__main__":
    main()
