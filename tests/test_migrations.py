"""Integration test for ParadeDB migrations (runs when TEST_DATABASE_URL is set)."""

from __future__ import annotations

import os
import re
from pathlib import Path

import psycopg
import pytest

from ai_service.infrastructure.cost.tracker import UsageKind
from ai_service.infrastructure.postgres.migrations import run_migrations

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="TEST_DATABASE_URL not set (ParadeDB integration test)",
)
async def test_initial_migration_applies_and_is_idempotent() -> None:
    db_url = os.environ["TEST_DATABASE_URL"]
    await run_migrations(db_url, MIGRATIONS_DIR)
    second_run = await run_migrations(db_url, MIGRATIONS_DIR)
    assert second_run == []

    expected_tables = {
        "documents",
        "parent_chunks",
        "chunks",
        "cards",
        "nuggets",
        "build_jobs",
        "build_job_items",
        "turn_traces",
        "llm_usage",
        "schema_migrations",
    }
    async with await psycopg.AsyncConnection.connect(db_url) as conn, conn.cursor() as cur:
        await cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        )
        tables = {row[0] for row in await cur.fetchall()}
    assert expected_tables.issubset(tables)


def test_every_usage_kind_is_allowed_by_the_latest_check_constraint() -> None:
    """A new UsageKind needs a migration, or its cost rows are rejected by the database."""
    checks = [
        match
        for path in sorted(MIGRATIONS_DIR.glob("*.sql"))
        for match in re.findall(r"CHECK \(kind IN \(([^)]*)\)\)", path.read_text("utf-8"))
        if "'L1'" in match
    ]
    assert {kind.value for kind in UsageKind} <= set(re.findall(r"'([^']+)'", checks[-1]))
