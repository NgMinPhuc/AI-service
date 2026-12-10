"""Hybrid BM25 + pgvector retrieval adapter."""

from ai_service.infrastructure.retrieval.hybrid_retriever import (
    HybridRetriever,
    RetrievedChunk,
)

__all__ = ["HybridRetriever", "RetrievedChunk"]
