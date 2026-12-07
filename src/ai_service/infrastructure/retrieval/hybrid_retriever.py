"""Parallel ParadeDB BM25 + pgvector dense retriever with RRF fusion (RAG_DESIGN §3)."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any, Protocol

from psycopg_pool import AsyncConnectionPool

from ai_service.application.knowledge.rrf import RetrievalConfig, rrf_fuse
from ai_service.domain.models import Chunk, ParentChunk
from ai_service.infrastructure.postgres.kb_repo import format_halfvec

_BM25_STRIP_RE = re.compile(r"[><]")
_BM25_SPECIAL_RE = re.compile(r'([+\-=&|!(){}\[\]^"~*?:\\/])')


def escape_like_pattern(value: str) -> str:
    """Escape SQL LIKE wildcards (\\, %, _) for use with ESCAPE '\\'."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def escape_bm25_query(query: str) -> str:
    """Escape ParadeDB/Tantivy BM25 query syntax metacharacters.

    Range operators (`>`, `<`) are replaced with spaces because Tantivy's
    query parser rejects backslash-escaped `\\>` in heading paths like `A > B`.
    """
    cleaned = _BM25_STRIP_RE.sub(" ", query)
    return _BM25_SPECIAL_RE.sub(r"\\\1", cleaned)


class QueryEmbedder(Protocol):
    async def embed_query(self, query: str) -> list[float]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk paired with its parent chunk text for contextual RAG grounding."""

    chunk: Chunk
    parent: ParentChunk | None = None


class HybridRetriever:
    """Runs ParadeDB BM25 and pgvector cosine search in parallel, then fuses via RRF."""

    def __init__(
        self,
        *,
        pool: AsyncConnectionPool[Any],
        embedder: QueryEmbedder,
        config: RetrievalConfig | None = None,
    ) -> None:
        self._pool = pool
        self._embedder = embedder
        self._config = config or RetrievalConfig()

    async def _search_bm25(
        self,
        query: str,
        *,
        skill_ids: list[str] | None,
        tier: int | None,
        heading_prefix: str | None,
        limit: int,
    ) -> list[Chunk]:
        clauses = ["c.index_text @@@ %s"]
        params: list[Any] = [escape_bm25_query(query)]

        if skill_ids:
            clauses.append("c.skills && %s::text[]")
            params.append(skill_ids)
        if tier is not None:
            clauses.append("c.tier = %s")
            params.append(tier)
        if heading_prefix:
            escaped = escape_like_pattern(heading_prefix)
            clauses.append(r"(c.heading_path = %s OR c.heading_path LIKE %s ESCAPE '\')")
            params.append(heading_prefix)
            params.append(f"{escaped} > %")

        where_sql = " AND ".join(clauses)
        sql = f"""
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
                c.attribution,
                paradedb.score(c.chunk_id) AS bm25_score
            FROM chunks c
            WHERE {where_sql}
            ORDER BY bm25_score DESC
            LIMIT %s
        """
        params.append(limit)

        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, tuple(params))
            rows = await cur.fetchall()

        return [_row_to_chunk(row) for row in rows]

    async def _search_vector(
        self,
        query_vec: list[float],
        *,
        skill_ids: list[str] | None,
        tier: int | None,
        heading_prefix: str | None,
        limit: int,
    ) -> list[Chunk]:
        vec_literal = format_halfvec(query_vec)
        clauses = ["c.embedding IS NOT NULL"]
        params: list[Any] = [vec_literal]

        if skill_ids:
            clauses.append("c.skills && %s::text[]")
            params.append(skill_ids)
        if tier is not None:
            clauses.append("c.tier = %s")
            params.append(tier)
        if heading_prefix:
            escaped = escape_like_pattern(heading_prefix)
            clauses.append(r"(c.heading_path = %s OR c.heading_path LIKE %s ESCAPE '\')")
            params.append(heading_prefix)
            params.append(f"{escaped} > %")

        where_sql = " AND ".join(clauses)
        sql = f"""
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
                c.attribution,
                1.0 - (c.embedding <=> %s::halfvec(512)) AS cosine_score
            FROM chunks c
            WHERE {where_sql}
            ORDER BY c.embedding <=> %s::halfvec(512) ASC
            LIMIT %s
        """
        # vec_literal used twice (SELECT score and ORDER BY distance)
        full_params = [vec_literal, *params[1:], vec_literal, limit]

        async with self._pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, tuple(full_params))
            rows = await cur.fetchall()

        return [_row_to_chunk(row) for row in rows]

    async def search(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int | None = None,
        heading_prefix: str | None = None,
        query_vector: list[float] | None = None,
    ) -> list[Chunk]:
        """Run BM25 and dense vector retrieval in parallel and fuse via RRF."""
        cfg = self._config
        effective_top_k = top_k if top_k is not None else cfg.rrf_top_k
        query_vec = (
            query_vector if query_vector is not None else await self._embedder.embed_query(query)
        )

        bm25_task = self._search_bm25(
            query,
            skill_ids=skill_ids,
            tier=cfg.tier,
            heading_prefix=heading_prefix,
            limit=cfg.bm25_limit,
        )
        vec_task = self._search_vector(
            query_vec,
            skill_ids=skill_ids,
            tier=cfg.tier,
            heading_prefix=heading_prefix,
            limit=cfg.vector_limit,
        )
        bm25_chunks, vec_chunks = await asyncio.gather(bm25_task, vec_task)

        return rrf_fuse([bm25_chunks, vec_chunks], k=cfg.rrf_k, top_k=effective_top_k)

    async def search_with_parents(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int | None = None,
        heading_prefix: str | None = None,
        query_vector: list[float] | None = None,
    ) -> list[RetrievedChunk]:
        """Search and attach each chunk's parent chunk for full section context."""
        chunks = await self.search(
            query,
            skill_ids=skill_ids,
            top_k=top_k,
            heading_prefix=heading_prefix,
            query_vector=query_vector,
        )
        parent_ids = list({c.parent_id for c in chunks if c.parent_id})
        parents: dict[str, ParentChunk] = {}
        if parent_ids:
            sql = """
                SELECT parent_id, document_id, heading_path, text, token_count
                FROM parent_chunks
                WHERE parent_id = ANY(%s)
            """
            async with self._pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(sql, (parent_ids,))
                rows = await cur.fetchall()
            parents = {
                str(r[0]): ParentChunk(
                    parent_id=str(r[0]),
                    document_id=str(r[1]),
                    heading_path=str(r[2]),
                    text=str(r[3]),
                    token_count=int(r[4]),
                )
                for r in rows
            }
        return [
            RetrievedChunk(chunk=c, parent=parents.get(c.parent_id) if c.parent_id else None)
            for c in chunks
        ]


def _row_to_chunk(row: tuple[Any, ...]) -> Chunk:
    return Chunk(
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
        score=float(row[10]) if row[10] is not None else 0.0,
    )
