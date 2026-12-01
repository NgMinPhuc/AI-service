"""Deterministic query-filter relaxation when rerank top-1 score falls below tau."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ai_service.domain.models import Chunk
from ai_service.domain.ports import Reranker


class ScopedRetriever(Protocol):
    """Retriever supporting optional heading_path prefix filtering for query expansion."""

    async def search(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int = 20,
        heading_prefix: str | None = None,
    ) -> list[Chunk]: ...


@dataclass(frozen=True)
class ExpansionResult:
    chunks: list[Chunk]
    stage: int  # 0 = initial, 1 = parent/sibling heading, 2 = unfiltered heading
    heading_prefix_used: str | None
    top_score: float


def parent_heading_path(heading_path: str | None, sep: str = " > ") -> str | None:
    """Return parent heading path by dropping the last segment, or None if already top-level."""
    if not heading_path:
        return None
    parts = [p.strip() for p in heading_path.split(sep) if p.strip()]
    if len(parts) <= 1:
        return None
    return sep.join(parts[:-1])


async def retrieve_with_expansion(
    *,
    query: str,
    retriever: ScopedRetriever,
    reranker: Reranker | None,
    skill_ids: list[str] | None = None,
    heading_prefix: str | None = None,
    tau: float = 0.50,
    rrf_top_k: int = 20,
    rerank_top_n: int = 8,
) -> ExpansionResult:
    """Run retrieval + rerank, relaxing heading_path filter if top-1 score < tau.

    Stages:
      0: initial `heading_prefix`
      1: parent heading (`parent_heading_path(heading_prefix)`) to include sibling sections
      2: drop `heading_prefix` filter completely (None)
    """

    async def _run_once(prefix: str | None) -> tuple[list[Chunk], float]:
        candidates = await retriever.search(
            query,
            skill_ids=skill_ids,
            top_k=rrf_top_k,
            heading_prefix=prefix,
        )
        if not candidates:
            return [], 0.0
        if reranker is not None:
            ranked = await reranker.rerank(query, candidates, top_n=rerank_top_n)
        else:
            ranked = candidates[:rerank_top_n]
        top_score = ranked[0].score if ranked else 0.0
        return ranked, top_score

    # Stage 0: initial filter
    chunks, top_score = await _run_once(heading_prefix)
    if chunks and top_score >= tau:
        return ExpansionResult(
            chunks=chunks,
            stage=0,
            heading_prefix_used=heading_prefix,
            top_score=top_score,
        )

    best_result = ExpansionResult(
        chunks=chunks,
        stage=0,
        heading_prefix_used=heading_prefix,
        top_score=top_score,
    )

    if heading_prefix is None:
        return best_result

    # Stage 1: relax to parent heading (includes siblings)
    parent_prefix = parent_heading_path(heading_prefix)
    if parent_prefix is not None:
        chunks_1, score_1 = await _run_once(parent_prefix)
        if score_1 > best_result.top_score or (not best_result.chunks and chunks_1):
            best_result = ExpansionResult(
                chunks=chunks_1,
                stage=1,
                heading_prefix_used=parent_prefix,
                top_score=score_1,
            )
        if chunks_1 and score_1 >= tau:
            return best_result

    # Stage 2: drop heading_prefix filter completely
    chunks_2, score_2 = await _run_once(None)
    if score_2 > best_result.top_score or (not best_result.chunks and chunks_2):
        best_result = ExpansionResult(
            chunks=chunks_2,
            stage=2,
            heading_prefix_used=None,
            top_score=score_2,
        )

    return best_result
