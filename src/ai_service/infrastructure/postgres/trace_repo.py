"""PostgreSQL TraceRepository for non-PII turn traces and daily LLM cost accounting."""

from __future__ import annotations

import hashlib

import psycopg

from ai_service.domain.models import TurnCost, TurnTrace


def hash_request_id(request_id: str) -> str:
    """Hash request_id with SHA-256 (idempotent if already a 64-char hex digest)."""
    if len(request_id) == 64 and all(c in "0123456789abcdef" for c in request_id):
        return request_id
    return hashlib.sha256(request_id.encode("utf-8")).hexdigest()


class PostgresTraceRepository:
    """Implements TraceRepository over PostgreSQL (never persists user text)."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    async def record_turn_trace(self, trace: TurnTrace) -> None:
        sql = """
            INSERT INTO turn_traces (
                trace_id,
                request_id,
                session_id,
                answer_sha256,
                guard_verdict,
                prompt_tokens,
                completion_tokens,
                estimated_cost_usd,
                latency_ms,
                model_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (trace_id) DO NOTHING
        """
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
        ):
            await conn.execute(
                sql,
                (
                    trace.trace_id,
                    hash_request_id(trace.request_id),
                    trace.session_id,
                    trace.answer_sha256,
                    trace.guard_verdict.value,
                    int(trace.prompt_tokens),
                    int(trace.completion_tokens),
                    float(trace.estimated_cost_usd),
                    int(trace.latency_ms),
                    trace.model_id,
                ),
            )

    async def record_llm_usage(
        self,
        *,
        model_id: str,
        cost: TurnCost,
        kind: str = "L1",
        latency_ms: int | None = None,
        job_id: str | None = None,
        trace_id: str | None = None,
        call_id: str = "",
    ) -> None:
        effective_latency = int(cost.latency_ms) if latency_ms is None else int(latency_ms)
        sql = """
            INSERT INTO llm_usage (
                call_id,
                kind,
                model_id,
                prompt_tokens,
                completion_tokens,
                estimated_cost_usd,
                latency_ms,
                job_id,
                trace_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
        ):
            await conn.execute(
                sql,
                (
                    call_id,
                    kind,
                    model_id,
                    int(cost.prompt_tokens),
                    int(cost.completion_tokens),
                    float(cost.estimated_cost_usd),
                    effective_latency,
                    job_id,
                    trace_id,
                ),
            )

    async def get_today_cost_usd(self) -> float:
        sql = """
            SELECT COALESCE(SUM(estimated_cost_usd), 0.0)
            FROM llm_usage
            WHERE usage_date = (NOW() AT TIME ZONE 'UTC')::date
        """
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(sql)
            row = await cur.fetchone()
            return float(row[0]) if row and row[0] is not None else 0.0
