"""Postgres JobRepository implementation (psycopg3 async) + in-memory helper."""

from __future__ import annotations

import json
from typing import Any

import psycopg

from ai_service.domain.models import (
    BuildJob,
    BuildJobItem,
    BuildJobStatus,
    BuildJobType,
)


class PostgresJobRepository:
    """Postgres-backed JobRepository for resumable offline build jobs."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    async def create_job(self, job: BuildJob) -> None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
        ):
            await conn.execute(
                """
                INSERT INTO build_jobs (
                    job_id, job_type, status, total_items, processed_items,
                    failed_items, cards_created, cards_verified,
                    estimated_cost_usd, error_message, started_at, finished_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (job_id) DO NOTHING
                """,
                (
                    job.job_id,
                    job.job_type.value,
                    job.status.value,
                    job.total_items,
                    job.processed_items,
                    job.failed_items,
                    job.cards_created,
                    job.cards_verified,
                    job.estimated_cost_usd,
                    job.error_message,
                    job.started_at,
                    job.finished_at,
                ),
            )

    async def update_job(self, job: BuildJob) -> None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
        ):
            await conn.execute(
                """
                UPDATE build_jobs
                SET status = %s,
                    total_items = %s,
                    processed_items = %s,
                    failed_items = %s,
                    cards_created = %s,
                    cards_verified = %s,
                    estimated_cost_usd = %s,
                    error_message = %s,
                    started_at = %s,
                    finished_at = %s
                WHERE job_id = %s
                """,
                (
                    job.status.value,
                    job.total_items,
                    job.processed_items,
                    job.failed_items,
                    job.cards_created,
                    job.cards_verified,
                    job.estimated_cost_usd,
                    job.error_message,
                    job.started_at,
                    job.finished_at,
                    job.job_id,
                ),
            )

    async def get_job(self, job_id: str) -> BuildJob | None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT job_id, job_type, status, total_items, processed_items,
                       failed_items, cards_created, cards_verified,
                       estimated_cost_usd, error_message, started_at, finished_at
                FROM build_jobs
                WHERE job_id = %s
                """,
                (job_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            return BuildJob(
                job_id=row[0],
                job_type=BuildJobType(row[1]),
                status=BuildJobStatus(row[2]),
                total_items=int(row[3]),
                processed_items=int(row[4]),
                failed_items=int(row[5]),
                cards_created=int(row[6]),
                cards_verified=int(row[7]),
                estimated_cost_usd=float(row[8]),
                error_message=row[9] or "",
                started_at=row[10],
                finished_at=row[11],
            )

    async def upsert_item(self, item: BuildJobItem) -> None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
        ):
            await conn.execute(
                """
                INSERT INTO build_job_items (
                    item_id, job_id, target_key, status, error_message, metadata, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (job_id, target_key) DO UPDATE SET
                    status = EXCLUDED.status,
                    error_message = EXCLUDED.error_message,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
                """,
                (
                    item.item_id,
                    item.job_id,
                    item.target_key,
                    item.status.value,
                    item.error_message,
                    json.dumps(item.metadata),
                ),
            )

    async def list_items(self, job_id: str) -> list[BuildJobItem]:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT item_id, job_id, target_key, status, error_message, metadata
                FROM build_job_items
                WHERE job_id = %s
                ORDER BY target_key ASC
                """,
                (job_id,),
            )
            rows = await cur.fetchall()
            items: list[BuildJobItem] = []
            for row in rows:
                raw_meta: Any = row[5]
                if isinstance(raw_meta, str):
                    meta = json.loads(raw_meta)
                elif isinstance(raw_meta, dict):
                    meta = {str(k): str(v) for k, v in raw_meta.items()}
                else:
                    meta = {}
                items.append(
                    BuildJobItem(
                        item_id=row[0],
                        job_id=row[1],
                        target_key=row[2],
                        status=BuildJobStatus(row[3]),
                        error_message=row[4] or "",
                        metadata=meta,
                    )
                )
            return items

    async def list_all_target_keys(self) -> set[str]:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT DISTINCT target_key FROM build_job_items")
            rows = await cur.fetchall()
            return {str(row[0]) for row in rows if row[0]}


class InMemoryJobRepository:
    """In-memory JobRepository for unit tests and local dry runs."""

    def __init__(self) -> None:
        self._jobs: dict[str, BuildJob] = {}
        self._items: dict[tuple[str, str], BuildJobItem] = {}

    async def create_job(self, job: BuildJob) -> None:
        if job.job_id not in self._jobs:
            self._jobs[job.job_id] = job

    async def update_job(self, job: BuildJob) -> None:
        self._jobs[job.job_id] = job

    async def get_job(self, job_id: str) -> BuildJob | None:
        return self._jobs.get(job_id)

    async def upsert_item(self, item: BuildJobItem) -> None:
        self._items[(item.job_id, item.target_key)] = item

    async def list_items(self, job_id: str) -> list[BuildJobItem]:
        return sorted(
            (it for (jid, _), it in self._items.items() if jid == job_id),
            key=lambda it: it.target_key,
        )

    async def list_all_target_keys(self) -> set[str]:
        return {item.target_key for item in self._items.values()}
