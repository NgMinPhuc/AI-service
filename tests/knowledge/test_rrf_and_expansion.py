"""Tests for RRF fusion formula and deterministic query expansion."""

from __future__ import annotations

import pytest

from ai_service.application.knowledge.query_expansion import (
    parent_heading_path,
    retrieve_with_expansion,
)
from ai_service.application.knowledge.rrf import rrf_fuse
from ai_service.domain.models import Chunk


def _chunk(cid: str, score: float = 0.0, heading: str = "python > gil") -> Chunk:
    return Chunk(
        chunk_id=cid,
        document_id="python",
        parent_id="p1",
        index_text=f"text {cid}",
        heading_path=heading,
        skills=("python",),
        tier=1,
        score=score,
    )


def test_rrf_fuse_exact_formula_and_tie_breaking() -> None:
    list_bm25 = [_chunk("c1"), _chunk("c2"), _chunk("c3")]
    list_vec = [_chunk("c2"), _chunk("c4"), _chunk("c1")]

    fused = rrf_fuse([list_bm25, list_vec], k=60, top_k=4)
    ids = [c.chunk_id for c in fused]
    # c2: 1/62 + 1/61 = 0.0325224...
    # c1: 1/61 + 1/63 = 0.0322664...
    # c4: 1/62 = 0.0161290...
    # c3: 1/63 = 0.0158730...
    assert ids == ["c2", "c1", "c4", "c3"]
    assert fused[0].score == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61 + 1.0 / 63)


def test_rrf_fuse_deduplicates_within_single_list() -> None:
    fused = rrf_fuse([[_chunk("c1"), _chunk("c1")]], k=60, top_k=5)
    assert len(fused) == 1
    assert fused[0].score == pytest.approx(1.0 / 61)


def test_parent_heading_path() -> None:
    assert parent_heading_path("python > concurrency > gil") == "python > concurrency"
    assert parent_heading_path("python > gil") == "python"
    assert parent_heading_path("python") is None
    assert parent_heading_path(None) is None


class _FakeScopedRetriever:
    def __init__(self, responses: dict[str | None, list[Chunk]]) -> None:
        self._responses = responses
        self.calls: list[str | None] = []

    async def search(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int = 20,
        heading_prefix: str | None = None,
    ) -> list[Chunk]:
        self.calls.append(heading_prefix)
        return self._responses.get(heading_prefix, [])


class _FakeReranker:
    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        *,
        top_n: int = 5,
    ) -> list[Chunk]:
        return sorted(chunks, key=lambda c: -c.score)[:top_n]


async def test_retrieve_with_expansion_stops_at_stage_0_when_above_tau() -> None:
    retriever = _FakeScopedRetriever(
        {"python > concurrency > gil": [_chunk("c1", score=0.85)]}
    )
    res = await retrieve_with_expansion(
        query="what is GIL",
        retriever=retriever,
        reranker=_FakeReranker(),
        heading_prefix="python > concurrency > gil",
        tau=0.50,
    )
    assert res.stage == 0
    assert res.top_score == pytest.approx(0.85)
    assert retriever.calls == ["python > concurrency > gil"]


async def test_retrieve_with_expansion_relaxes_to_parent_then_unfiltered() -> None:
    retriever = _FakeScopedRetriever(
        {
            "python > concurrency > gil": [_chunk("c1", score=0.20)],
            "python > concurrency": [_chunk("c2", score=0.40)],
            None: [_chunk("c3", score=0.75)],
        }
    )
    res = await retrieve_with_expansion(
        query="multiprocessing vs threading",
        retriever=retriever,
        reranker=_FakeReranker(),
        heading_prefix="python > concurrency > gil",
        tau=0.50,
    )
    assert res.stage == 2
    assert res.heading_prefix_used is None
    assert res.chunks[0].chunk_id == "c3"
    assert retriever.calls == [
        "python > concurrency > gil",
        "python > concurrency",
        None,
    ]
