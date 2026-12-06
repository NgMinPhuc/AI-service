"""AWS Bedrock Cohere Rerank 3.5 adapter implementing Reranker port."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

import boto3

from ai_service.domain.models import Chunk
from ai_service.infrastructure.bedrock.retry import run_with_deadline_retry
from ai_service.infrastructure.cost.pricing import ModelPrice, estimate_search_cost_usd
from ai_service.infrastructure.cost.tracker import CostTracker, UsageKind, UsageRecord

logger = logging.getLogger(__name__)


class CohereReranker:
    """Calls Bedrock `bedrock-agent-runtime` Rerank API (Cohere Rerank 3.5)."""

    def __init__(
        self,
        *,
        region_name: str = "ap-southeast-1",
        model_id: str = "cohere.rerank-v3-5:0",
        pricing: dict[str, ModelPrice] | None = None,
        cost_tracker: CostTracker | None = None,
        boto_client: Any | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._region_name = region_name
        self._model_id = model_id
        self._model_arn = (
            model_id
            if model_id.startswith("arn:")
            else f"arn:aws:bedrock:{region_name}::foundation-model/{model_id}"
        )
        self._pricing = pricing
        self._cost_tracker = cost_tracker
        self._max_attempts = max_attempts
        self._client = boto_client or boto3.client(
            "bedrock-agent-runtime", region_name=region_name
        )

    async def score_texts(
        self,
        query: str,
        texts: list[str],
        *,
        deadline: float | None = None,
        trace_id: str | None = None,
    ) -> list[float]:
        """Score texts against query in a single Rerank call, returning scores in input order."""
        if not texts:
            return []

        if self._cost_tracker is not None:
            est_cost = estimate_search_cost_usd(self._model_id, 1, pricing=self._pricing)
            await self._cost_tracker.check_budget(estimated_cost_usd=est_cost)

        sources = [
            {
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {"text": text},
                },
            }
            for text in texts
        ]

        def _invoke() -> dict[str, Any]:
            return dict(
                self._client.rerank(
                    queries=[{"type": "TEXT", "textQuery": {"text": query}}],
                    sources=sources,
                    rerankingConfiguration={
                        "type": "BEDROCK_RERANKING_MODEL",
                        "bedrockRerankingConfiguration": {
                            "modelConfiguration": {"modelArn": self._model_arn},
                            "numberOfResults": len(texts),
                        },
                    },
                )
            )

        started = time.monotonic()
        response = await run_with_deadline_retry(
            _invoke,
            operation="rerank",
            model_id=self._model_id,
            deadline=deadline,
            max_attempts=self._max_attempts,
        )
        latency_ms = int((time.monotonic() - started) * 1000)

        cost_usd = estimate_search_cost_usd(self._model_id, 1, pricing=self._pricing)
        if self._cost_tracker is not None:
            await self._cost_tracker.record(
                UsageRecord(
                    kind=UsageKind.RERANK,
                    model_id=self._model_id,
                    estimated_cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    trace_id=trace_id,
                )
            )

        scores = [0.0] * len(texts)
        for item in response.get("results", []):
            idx = int(item.get("index", -1))
            if 0 <= idx < len(texts):
                scores[idx] = float(item.get("relevanceScore", 0.0))

        logger.info(
            "bedrock_rerank_completed",
            extra={
                "region": self._region_name,
                "model_id": self._model_id,
                "doc_count": len(texts),
                "latency_ms": latency_ms,
            },
        )
        return scores

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        *,
        top_n: int = 5,
        deadline: float | None = None,
        trace_id: str | None = None,
    ) -> list[Chunk]:
        """Reranker port: score candidate chunks and return top_n sorted descending."""
        if not chunks or top_n <= 0:
            return []
        scores = await self.score_texts(
            query,
            [chunk.index_text for chunk in chunks],
            deadline=deadline,
            trace_id=trace_id,
        )
        scored = [replace(chunk, score=score) for chunk, score in zip(chunks, scores, strict=True)]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_n]
