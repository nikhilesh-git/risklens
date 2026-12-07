"""Minimal, ordered SQL migrations tracked in ``schema_migrations``.

The original ``sql/schema.sql`` remains the baseline (it is also mounted into the PostgreSQL
container's init directory). New schema changes go into ``sql/migrations/NNNN_name.sql`` and
are applied exactly once, in order:

    python -m risklens.migrations            # apply pending migrations
    python -m risklens.migrations --status   # list applied / pending
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine, text

from risklens.config import get_settings
from risklens.db import execute_sql_file, get_engine

_TRACKING_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations "
    "(version VARCHAR(128) PRIMARY KEY, applied_at VARCHAR(40))"
)


def migrations_dir() -> Path:
    return get_settings().project_root / "sql" / "migrations"


def _applied(engine: Engine) -> set[str]:
    with engine.begin() as conn:
        conn.execute(text(_TRACKING_DDL))
        return {r[0] for r in conn.execute(text("SELECT version FROM schema_migrations"))}


def pending_migrations(engine: Engine) -> list[Path]:
    done = _applied(engine)
    return [p for p in sorted(migrations_dir().glob("*.sql")) if p.stem not in done]


def apply_migrations(engine: Engine) -> list[str]:
    """Apply pending migrations in filename order; returns the versions applied."""
    applied: list[str] = []
    for path in pending_migrations(engine):
        execute_sql_file(engine, path)
        with engine.begin() as conn:
            conn.execute(
                text("INSERT INTO schema_migrations (version, applied_at) VALUES (:v, :t)"),
                {"v": path.stem, "t": datetime.now(UTC).isoformat()},
            )
        applied.append(path.stem)
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply RiskLens SQL migrations.")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    engine = get_engine(args.database_url)
    # Baseline tables first (idempotent CREATE IF NOT EXISTS).
    execute_sql_file(engine, get_settings().project_root / "sql" / "schema.sql")
    if args.status:
        done = _applied(engine)
        for p in sorted(migrations_dir().glob("*.sql")):
            print(f"{'applied' if p.stem in done else 'pending'}  {p.stem}")
        return
    applied = apply_migrations(engine)
    print(f"Applied {len(applied)} migration(s): {applied}" if applied else "Schema up to date.")


if __name__ == "__main__":
    main()
