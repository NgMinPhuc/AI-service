"""Tests for shared document chunker ported from docs/chunk/chunk_embed.py."""

from __future__ import annotations

from ai_service.infrastructure.chunking import (
    MAX_TOK,
    MIN_TOK,
    PARENT_MAX_TOK,
    ChunkMetadata,
    MarkdownDocumentChunker,
    chunk_file_raw,
)

SAMPLE_MD_1 = """---
title: PostgreSQL Indexing
---
<!-- comment to strip -->
# PostgreSQL Indexing

## B-Tree Indexes

B-tree indexes are the default index type in PostgreSQL and handle equality and range queries
on data that can be sorted into some ordering. When a query involves comparison operators such
as less-than, less-than-or-equal, equal, greater-than-or-equal, or greater-than, the PostgreSQL
query planner will consider using a B-tree index whenever an indexed column is involved in such
a comparison.

```sql
CREATE INDEX idx_orders_created_at ON orders (created_at DESC);
```

### Multi-Column Indexes

A multicolumn B-tree index can be used with query conditions that involve any subset of the
index's columns, but the index is most efficient when there are constraints on the leading
(leftmost) columns. The exact rule is that equality constraints on leading columns, plus any
inequality constraint on the first column that does not have an equality constraint, will be
used to limit the portion of the index that is scanned.

## Hash Indexes

Hash indexes store a 32-bit hash code derived from the value of the indexed column. Hence,
such indexes can only handle simple equality comparisons.
"""

SAMPLE_RST_2 = """Python Asyncio
==============

Event Loop
----------

The event loop is the core of every asyncio application. Event loops run asynchronous tasks
and callbacks, perform network IO operations, and run subprocesses. Application developers
should typically use the high-level asyncio functions, such as ``asyncio.run()``, and should
rarely need to reference the loop object or call its methods.

Coroutines
----------

Coroutines declared with the async/await syntax are the preferred way of writing asyncio
applications. Running a coroutine requires scheduling it on an event loop or awaiting it from
another coroutine. Tasks are used to schedule coroutines concurrently so that multiple IO-bound
operations can make progress without blocking the main thread.
"""

SAMPLE_LONG_MD_3 = "# System Design\n\n## Caching\n\n" + "\n\n".join(
    f"Paragraph {i}: Caching reduces database load by storing frequently accessed key-value pairs "
    "in fast in-memory stores like Redis or Memcached. Cache invalidation strategies include TTL "
    "expiration, write-through, write-behind, and cache-aside patterns depending on consistency."
    for i in range(25)
)


def test_chunk_file_raw_markdown_heading_path_and_limits() -> None:
    meta = ChunkMetadata(
        source_id="pg_docs",
        skill="postgresql",
        tier="B",
        split="train",
        license_spdx="PostgreSQL",
    )
    chunks, parents = chunk_file_raw(meta, "docs/indexing.md", SAMPLE_MD_1)

    assert len(chunks) >= 1
    assert len(parents) >= 1
    for c in chunks:
        assert c["heading_path"].startswith("postgresql > PostgreSQL Indexing")
        assert c["n_tokens"] <= MAX_TOK
        assert c["source_id"] == "pg_docs"
        assert c["license"] == "PostgreSQL"
        assert "<!--" not in c["text"]
    for p in parents:
        assert p["n_tokens"] <= PARENT_MAX_TOK


def test_chunk_file_raw_rst_parser() -> None:
    meta = ChunkMetadata(source_id="py_docs", skill="python", license_spdx="PSF-2.0")
    chunks, parents = chunk_file_raw(meta, "asyncio.rst", SAMPLE_RST_2)

    assert len(chunks) >= 1
    assert any("Event Loop" in c["heading_path"] for c in chunks)
    assert all(c["n_tokens"] <= MAX_TOK for c in chunks)
    assert all(p["n_tokens"] <= PARENT_MAX_TOK for p in parents)


def test_chunk_file_raw_long_document_splits_within_bounds() -> None:
    meta = ChunkMetadata(source_id="sd_docs", skill="system-design", license_spdx="CC-BY-4.0")
    chunks, parents = chunk_file_raw(meta, "caching.md", SAMPLE_LONG_MD_3)

    assert len(chunks) >= 2
    for c in chunks[:-1]:
        assert MIN_TOK <= c["n_tokens"] <= MAX_TOK
    assert chunks[-1]["n_tokens"] <= MAX_TOK
    assert all(p["n_tokens"] <= PARENT_MAX_TOK for p in parents)


def test_markdown_document_chunker_produces_domain_models() -> None:
    chunker = MarkdownDocumentChunker()
    chunks, parents = chunker.chunk_markdown(
        document_id="doc-pg-1",
        title="PostgreSQL Indexing",
        content_markdown=SAMPLE_MD_1,
        skill_ids=("postgresql", "sql"),
        license_spdx="PostgreSQL",
        attribution="PostgreSQL Global Development Group",
    )

    assert len(chunks) >= 1
    assert len(parents) >= 1
    parent_ids = {p.parent_id for p in parents}
    for chunk in chunks:
        assert chunk.document_id == "doc-pg-1"
        assert chunk.skills == ("postgresql", "sql")
        assert chunk.parent_id in parent_ids
        assert chunk.index_text.startswith(chunk.heading_path + "\n\n")
        assert chunk.license == "PostgreSQL"
