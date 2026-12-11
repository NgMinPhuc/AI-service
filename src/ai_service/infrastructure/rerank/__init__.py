"""Self-hosted reranker adapters and provider factory."""

from ai_service.infrastructure.rerank.factory import build_reranker
from ai_service.infrastructure.rerank.local_cross_encoder import LocalCrossEncoderReranker

__all__ = ["LocalCrossEncoderReranker", "build_reranker"]
