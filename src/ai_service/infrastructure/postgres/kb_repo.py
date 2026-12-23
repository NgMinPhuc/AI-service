"""PostgreSQL repository for KB documents, parent chunks, and indexed chunks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from psycopg_pool import AsyncConnectionPool

from ai_service.domain.models import Chunk, Document, ParentChunk


def format_halfvec(values: tuple[float, ...] | list[float] | None) -> str | None:
    """Format a dense vector as pgvector literal string '[v1,v2,...]'."""
    if values is None:
        return None
    return "[" + ",".join(f"{v:.7g}" for v in values) + "]"


class PostgresKbRepository:
    """Implements KbRepository over ParadeDB / PostgreSQL via psycopg AsyncConnectionPool."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        self._pool = pool

    async def upsert_document(self, document: Document) -> None:
        sql = """
            INSERT INTO documents (
                document_id, title, source_url, license, attribution,
                content_hash, hint_skill_ids
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id) DO UPDATE SET
                title = EXCLUDED.title,
                source_url = EXCLUDED.source_url,
                license = EXCLUDED.license,
                attribution = EXCLUDED.attribution,
                content_hash = EXCLUDED.content_hash,
                hint_skill_ids = EXCLUDED.hint_skill_ids,
                updated_at = NOW()
        """
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                sql,
                (
                    document.document_id,
                    document.title,
                    document.source_url,
                    document.license,
                    document.attribution,
                    document.content_hash,
                    list(document.hint_skill_ids),
                ),
            )
            await conn.commit()

    async def save_parent_chunks(self, parents: list[ParentChunk]) -> None:
        if not parents:
            return
        sql = """
            INSERT INTO parent_chunks (parent_id, document_id, heading_path, text, token_count)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (parent_id) DO NOTHING
        """
        rows = [
            (p.parent_id, p.document_id, p.heading_path, p.text, p.token_count)
            for p in parents
        ]
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(sql, rows)
            await conn.commit()

    async def save_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        sql = """
            INSERT INTO chunks (
                chunk_id, document_id, parent_id, index_text, heading_path,
                skills, tier, split, license, attribution, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::halfvec)
            ON CONFLICT (chunk_id) DO NOTHING
        """
        rows = [
            (
                c.chunk_id,
                c.document_id,
                c.parent_id,
                c.index_text,
                c.heading_path,
                list(c.skills),
                c.tier,
                c.split,
                c.license,
                c.attribution,
                format_halfvec(c.embedding),
            )
            for c in chunks
        ]
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.executemany(sql, rows)
            await conn.commit()

    async def get_skill_chunks(
        self,
        skill_ids: list[str],
        *,
        limit_per_skill: int = 5,
    ) -> dict[str, list[Chunk]]:
        """Return top Tier B (tier=1) chunks for each requested skill ID."""
        result: dict[str, list[Chunk]] = {sid: [] for sid in skill_ids}
        if not skill_ids or limit_per_skill <= 0:
            return result

        sql = """
            SELECT
                c.chunk_id,
                c.document_id,
                c.parent_id,
                c.index_text,
                c.heading_path,
                c.skills,
                c.tier,
                c.split,
                c.license,
                c.attribution
            FROM chunks c
            WHERE c.tier = 1
              AND c.skills && ARRAY[%s]::text[]
            ORDER BY c.chunk_id ASC
            LIMIT %s
        """
        async with self._pool.connection() as conn, conn.cursor() as cur:
            for sid in skill_ids:
                await cur.execute(sql, (sid, limit_per_skill))
                rows = await cur.fetchall()
                result[sid] = [
                    Chunk(
                        chunk_id=str(row[0]),
                        document_id=str(row[1]),
                        parent_id=str(row[2]) if row[2] is not None else None,
                        index_text=str(row[3]),
                        heading_path=str(row[4]),
                        skills=tuple(row[5] or ()),
                        tier=int(row[6]),
                        split=str(row[7]),
                        license=str(row[8]),
                        attribution=str(row[9]),
                    )
                    for row in rows
                ]
        return result

    async def get_chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        """Return stored chunks keyed by ID; unknown IDs are left out."""
        if not chunk_ids:
            return {}
        sql = """
            SELECT chunk_id, document_id, parent_id, index_text, heading_path,
                   skills, tier, split, license, attribution
            FROM chunks
            WHERE chunk_id = ANY(%s)
        """
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, (list(chunk_ids),))
            rows = await cur.fetchall()
        return {
            str(row[0]): Chunk(
                chunk_id=str(row[0]),
                document_id=str(row[1]),
                parent_id=str(row[2]) if row[2] is not None else None,
                index_text=str(row[3]),
                heading_path=str(row[4]),
                skills=tuple(row[5] or ()),
                tier=int(row[6]),
                split=str(row[7]),
                license=str(row[8]),
                attribution=str(row[9]),
            )
            for row in rows
        }

    async def get_parent_chunks_by_ids(
        self,
        parent_ids: list[str],
    ) -> dict[str, ParentChunk]:
        if not parent_ids:
            return {}
        sql = """
            SELECT parent_id, document_id, heading_path, text, token_count
            FROM parent_chunks
            WHERE parent_id = ANY(%s)
        """
        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, (parent_ids,))
            rows = await cur.fetchall()
        return {
            str(row[0]): ParentChunk(
                parent_id=str(row[0]),
                document_id=str(row[1]),
                heading_path=str(row[2]),
                text=str(row[3]),
                token_count=int(row[4]),
            )
            for row in rows
        }
