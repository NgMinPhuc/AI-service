"""Lightweight SQL migration runner backed by schema_migrations table."""

from __future__ import annotations

import logging
from pathlib import Path

import psycopg

logger = logging.getLogger(__name__)


async def run_migrations(database_url: str, migrations_dir: Path) -> list[str]:
    """Apply pending *.sql migration files in lexical order."""
    if not migrations_dir.is_dir():
        raise FileNotFoundError(f"Migrations directory not found: {migrations_dir}")

    sql_files = sorted(migrations_dir.glob("*.sql"))
    applied_now: list[str] = []

    async with await psycopg.AsyncConnection.connect(database_url) as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        await conn.commit()

        async with conn.cursor() as cur:
            await cur.execute("SELECT version FROM schema_migrations")
            already_applied = {row[0] for row in await cur.fetchall()}

        for sql_file in sql_files:
            version = sql_file.name
            if version in already_applied:
                continue
            sql = sql_file.read_text(encoding="utf-8")
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)",
                    (version,),
                )
            applied_now.append(version)
            logger.info("migration_applied", extra={"version": version})

    return applied_now
