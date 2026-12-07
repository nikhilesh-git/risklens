"""Database connectivity and schema initialization utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import Engine, create_engine, text

from risklens.config import get_settings


def get_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for PostgreSQL or SQLite."""
    settings = get_settings()
    url = database_url or settings.database_url
    if url.startswith("sqlite:///"):
        db_path = Path(url.removeprefix("sqlite:///"))
        if not db_path.is_absolute():
            db_path = settings.project_root / db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{db_path.as_posix()}"
    return create_engine(url, future=True)


def is_postgres(engine: Engine) -> bool:
    """Return True if the engine targets PostgreSQL."""
    return engine.dialect.name == "postgresql"


def execute_sql_file(engine: Engine, sql_path: Path) -> None:
    """Execute semicolon-separated SQL statements from a file."""
    lines = [
        line
        for line in sql_path.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("--")
    ]
    sql_text = "\n".join(lines)
    if not is_postgres(engine):
        sql_text = sql_text.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
    statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


def ensure_schema(engine: Engine) -> None:
    """Initialize core tables from sql/schema.sql, then apply pending sql/migrations."""
    from risklens.migrations import apply_migrations

    settings = get_settings()
    execute_sql_file(engine, settings.project_root / "sql" / "schema.sql")
    apply_migrations(engine)


def write_dataframe(
    df: pd.DataFrame,
    table_name: str,
    engine: Engine,
    if_exists: str = "replace",
    chunksize: int = 25000,
) -> int:
    """Write a pandas DataFrame to SQL in chunks and return rows written."""
    method: Any = None
    if is_postgres(engine):
        method = "multi"
    df.to_sql(
        table_name,
        con=engine,
        if_exists=if_exists,
        index=False,
        chunksize=chunksize if not is_postgres(engine) else 5000,
        method=method,
    )
    return len(df)
