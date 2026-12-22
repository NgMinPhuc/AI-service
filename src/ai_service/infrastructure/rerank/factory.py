"""Factory for constructing the configured Reranker adapter."""

from __future__ import annotations

from ai_service.domain.ports import Reranker
from ai_service.infrastructure.bedrock.reranker import CohereReranker
from ai_service.infrastructure.config import RerankProvider, Settings
from ai_service.infrastructure.cost.tracker import CostTracker
from ai_service.infrastructure.fakes import FakeReranker
from ai_service.infrastructure.rerank.local_cross_encoder import LocalCrossEncoderReranker


def build_reranker(
    settings: Settings,
    *,
    cost_tracker: CostTracker | None = None,
) -> Reranker:
    """Build the reranker adapter selected by RERANK_PROVIDER / RERANK_FAKE."""
    provider = settings.effective_rerank_provider
    if provider == RerankProvider.FAKE:
        return FakeReranker()
    if provider == RerankProvider.LOCAL:
        return LocalCrossEncoderReranker(
            model_path=settings.rerank_model_path,
            max_length=settings.rerank_max_length,
            dtype=settings.rerank_dtype,
        )
    return CohereReranker(
        region_name=settings.aws_region,
        model_id=settings.rerank_model_id,
        cost_tracker=cost_tracker,
    )
