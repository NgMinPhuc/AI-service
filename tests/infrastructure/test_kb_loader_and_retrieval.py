"""Tests for KB loader utilities, embedding truncation/normalization, and HybridRetriever."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_service.application.knowledge.rrf import RetrievalConfig
from ai_service.domain.errors import ValidationError
from ai_service.infrastructure.embedding.parity import verify_kaggle_parity
from ai_service.infrastructure.embedding.qwen3_embedder import (
    FakeEmbedder,
    truncate_and_normalize,
)
from ai_service.infrastructure.postgres.kb_loader import (
    load_sources_tsv,
    sha256_file,
    verify_manifest_sha256,
)
from ai_service.infrastructure.retrieval.hybrid_retriever import (
    HybridRetriever,
    escape_bm25_query,
    escape_like_pattern,
)


def test_truncate_and_normalize_matryoshka_512() -> None:
    raw = np.arange(1, 1025, dtype=np.float32).reshape(1, 1024)
    out = truncate_and_normalize(raw, dim=512)
    assert out.shape == (1, 512)
    assert float(np.linalg.norm(out[0])) == pytest.approx(1.0, abs=1e-5)


def test_verify_manifest_sha256_pass_and_mismatch(tmp_path: Path) -> None:
    f1 = tmp_path / "chunks.parquet"
    f1.write_bytes(b"chunks-data")
    f2 = tmp_path / "parents.parquet"
    f2.write_bytes(b"parents-data")
    f3 = tmp_path / "emb_qwen3_0.6b_d512.npy"
    f3.write_bytes(b"emb-data")

    manifest = {
        "files": {
            "chunks.parquet": sha256_file(f1),
            "parents.parquet": sha256_file(f2),
            "emb_qwen3_0.6b_d512.npy": sha256_file(f3),
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    parsed = verify_manifest_sha256(tmp_path)
    assert "files" in parsed

    # Corrupt one file and expect ValidationError
    f1.write_bytes(b"tampered")
    with pytest.raises(ValidationError, match="SHA-256 mismatch"):
        verify_manifest_sha256(tmp_path)


def test_load_sources_tsv(tmp_path: Path) -> None:
    tsv = tmp_path / "SOURCES.tsv"
    tsv.write_text(
        "id\tgroup\ttier\tskill\turl\trevision\tlicense_spdx\tnote\n"
        "python\tkb\tB\tpython\thttps://docs.python.org\tv3.12\tPSF-2.0\tofficial\n",
        encoding="utf-8",
    )
    sources = load_sources_tsv(tsv)
    assert "python" in sources
    assert sources["python"].license_spdx == "PSF-2.0"
    assert "https://docs.python.org" in sources["python"].attribution


class _FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    async def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self._last_sql = sql
        self._last_params = params

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakePool:
    def __init__(self, bm25_rows: list[tuple[Any, ...]], vec_rows: list[tuple[Any, ...]]) -> None:
        self._bm25_rows = bm25_rows
        self._vec_rows = vec_rows
        self._call_idx = 0

    @asynccontextmanager
    async def connection(self) -> Any:
        rows = self._bm25_rows if self._call_idx == 0 else self._vec_rows
        self._call_idx += 1

        class _Conn:
            def cursor(self_inner) -> _FakeCursor:
                return _FakeCursor(rows)

        yield _Conn()


async def test_hybrid_retriever_runs_bm25_and_vector_and_fuses_rrf() -> None:
    bm25_rows = [
        ("c1", "python", "p1", "GIL text", "python > gil", ["python"], 1, "train", "PSF", "", 12.0),
        (
            "c2", "python", "p2", "Thread text", "python > thread",
            ["python"], 1, "train", "PSF", "", 8.0,
        ),
    ]
    vec_rows = [
        (
            "c2", "python", "p2", "Thread text", "python > thread",
            ["python"], 1, "train", "PSF", "", 0.91,
        ),
        (
            "c3", "python", "p3", "Async text", "python > async",
            ["python"], 1, "train", "PSF", "", 0.85,
        ),
    ]
    retriever = HybridRetriever(
        pool=_FakePool(bm25_rows, vec_rows),  # type: ignore[arg-type]
        embedder=FakeEmbedder(dim=512),
        config=RetrievalConfig(rrf_k=60, rrf_top_k=3),
    )
    results = await retriever.search("python GIL", skill_ids=["python"])
    assert [c.chunk_id for c in results] == ["c2", "c1", "c3"]
    assert results[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)


class _RecordingPool:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self._rows = rows or []
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    @asynccontextmanager
    async def connection(self) -> Any:
        pool = self

        class _Cur:
            async def __aenter__(self) -> _Cur:
                return self

            async def __aexit__(self, *args: object) -> None:
                pass

            async def execute(self, sql: str, params: tuple[Any, ...]) -> None:
                pool.executed.append((sql, params))

            async def fetchall(self) -> list[tuple[Any, ...]]:
                return pool._rows

        class _Conn:
            def cursor(self_inner) -> _Cur:
                return _Cur()

        yield _Conn()


async def test_hybrid_retriever_uses_provided_query_vector_without_reembedding() -> None:
    calls = 0

    class _CountingEmbedder:
        async def embed_query(self, query: str) -> list[float]:
            nonlocal calls
            calls += 1
            return [0.0] * 512

    pool = _RecordingPool()
    retriever = HybridRetriever(
        pool=pool,  # type: ignore[arg-type]
        embedder=_CountingEmbedder(),
        config=RetrievalConfig(rrf_k=60, rrf_top_k=3),
    )
    precomputed = [0.1] * 512
    await retriever.search("python GIL", query_vector=precomputed)
    await retriever.search_with_parents("python GIL", query_vector=precomputed)
    assert calls == 0


async def test_hybrid_retriever_heading_prefix_escapes_like_and_prevents_sibling_match() -> None:
    assert escape_like_pattern(r"A_1 > 100% \ B") == r"A\_1 > 100\% \\ B"

    pool = _RecordingPool()
    retriever = HybridRetriever(
        pool=pool,  # type: ignore[arg-type]
        embedder=FakeEmbedder(dim=512),
    )
    await retriever.search("index", heading_prefix="A > B")
    assert len(pool.executed) == 2
    for sql, params in pool.executed:
        assert r"(c.heading_path = %s OR c.heading_path LIKE %s ESCAPE '\')" in sql
        assert "A > B" in params
        assert "A > B > %" in params
        # Must NOT use naive prefix% that would match sibling "A > BC"
        assert "A > B%" not in params


async def test_hybrid_retriever_escapes_bm25_special_characters() -> None:
    raw_query = 'select "foo": (bar)* +baz -qux !~^[]{} /\\'
    escaped = escape_bm25_query(raw_query)
    for ch in ':"()*+-/\\~^[]{}!':
        assert f"\\{ch}" in escaped

    heading_query = "python Python > Lists > Comprehensions <basic>"
    escaped_heading = escape_bm25_query(heading_query)
    assert ">" not in escaped_heading
    assert "<" not in escaped_heading
    assert "Lists" in escaped_heading
    assert "Comprehensions" in escaped_heading

    pool = _RecordingPool()
    retriever = HybridRetriever(
        pool=pool,  # type: ignore[arg-type]
        embedder=FakeEmbedder(dim=512),
    )
    await retriever.search(raw_query)
    bm25_calls = [(sql, params) for sql, params in pool.executed if "@@@" in sql]
    assert len(bm25_calls) == 1
    assert bm25_calls[0][1][0] == escaped


@pytest.mark.slow
async def test_kaggle_embedding_parity_real_model(tmp_path: Path) -> None:
    """Real Qwen3-0.6B CPU parity check against Kaggle .npy (skipped unless model & data exist)."""
    model_path = Path(os.environ.get("EMBED_MODEL_PATH", "/models/Qwen3-Embedding-0.6B"))
    data_dir = Path(os.environ.get("KB_DATA_DIR", "../docs/chunk/output"))
    if not model_path.exists() or not (data_dir / "chunks.parquet").exists():
        pytest.skip("Real Qwen3-0.6B model or KB data_dir not present locally")

    report = await verify_kaggle_parity(
        data_dir=data_dir,
        model_path=model_path,
        sample_size=200,
        output_dir=tmp_path,
    )
    assert report.passed_cosine_threshold, f"min_cosine={report.min_cosine:.4f} < 0.99"
