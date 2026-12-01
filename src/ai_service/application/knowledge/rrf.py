"""Deterministic Reciprocal Rank Fusion (RRF) and retrieval configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace

from ai_service.domain.models import Chunk


@dataclass(frozen=True)
class RetrievalConfig:
    """Configurable retrieval parameters for ablation studies (RAG_DESIGN §3)."""

    rrf_k: int = 60
    bm25_limit: int = 50
    vector_limit: int = 50
    rrf_top_k: int = 20
    rerank_top_n: int = 8
    tier: int | None = 1  # Default Tier B (1); None disables tier filter
    expand_tau: float = 0.50


def rrf_fuse(
    ranked_lists: list[list[Chunk]],
    *,
    k: int = 60,
    top_k: int = 20,
) -> list[Chunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion.

    Formula: score(d) = sum_{L} 1 / (k + rank_L(d)), where rank_L(d) is 1-indexed.
    Ties are broken deterministically by chunk_id ascending.
    """
    if k <= 0:
        raise ValueError(f"rrf_k must be positive, got {k}")
    if top_k <= 0:
        return []

    scores: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, chunk in enumerate(ranked, start=1):
            if chunk.chunk_id in seen_in_list:
                continue
            seen_in_list.add(chunk.chunk_id)
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            if chunk.chunk_id not in chunks_by_id:
                chunks_by_id[chunk.chunk_id] = chunk

    ordered_ids = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], cid),
    )[:top_k]

    return [replace(chunks_by_id[cid], score=scores[cid]) for cid in ordered_ids]
