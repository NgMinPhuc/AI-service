"""Self-hosted BAAI/bge-reranker-v2-m3 CPU cross-encoder adapter implementing Reranker port."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from ai_service.domain.models import Chunk

logger = logging.getLogger(__name__)


def _sigmoid(logit: float) -> float:
    """Numerically stable sigmoid mapping raw cross-encoder logits to (0, 1)."""
    if logit >= 0.0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_val = math.exp(logit)
    return exp_val / (1.0 + exp_val)


class LocalCrossEncoderReranker:
    """Loads BAAI/bge-reranker-v2-m3 lazily once on CPU and scores chunks in [0, 1]."""

    def __init__(
        self,
        model_path: str | Path = "/models/bge-reranker-v2-m3",
        *,
        batch_size: int = 16,
        max_length: int = 512,
        device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        self._model_path = str(model_path)
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = device
        self._model: Any = model
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def model_path(self) -> str:
        return self._model_path

    def load(self) -> None:
        """Load the CrossEncoder model once into CPU memory (thread-safe)."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from sentence_transformers import CrossEncoder
            from torch import nn

            # CrossEncoder applies Sigmoid by default for num_labels=1. Force raw logits so
            # _score_sync applies sigmoid once; twice squashes scores into 0.5-0.73.
            self._model = CrossEncoder(
                self._model_path,
                device=self._device,
                max_length=self._max_length,
                activation_fn=nn.Identity(),
            )

    def warmup(self) -> None:
        """Load the model and run a dummy prediction to warm up CPU inference."""
        self.load()
        self._score_sync("warmup", ["warmup"])

    def _score_sync(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        self.load()
        pairs = [(query, text) for text in texts]
        started = time.monotonic()
        with self._infer_lock:
            raw_scores = self._model.predict(
                pairs,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        scores = [_sigmoid(float(val)) for val in raw_scores]
        latency_ms = int((time.monotonic() - started) * 1000)
        logger.info(
            "local_rerank_completed",
            extra={
                "model_path": self._model_path,
                "doc_count": len(texts),
                "latency_ms": latency_ms,
            },
        )
        return scores

    async def score_texts(self, query: str, texts: list[str]) -> list[float]:
        """Score texts against query on a worker thread, returning sigmoid scores in [0, 1]."""
        if not texts:
            return []
        return await asyncio.to_thread(self._score_sync, query, list(texts))

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        *,
        top_n: int = 5,
    ) -> list[Chunk]:
        """Reranker port: score candidate chunks and return top_n sorted descending."""
        if not chunks or top_n <= 0:
            return []
        scores = await self.score_texts(query, [chunk.index_text for chunk in chunks])
        scored = [replace(chunk, score=score) for chunk, score in zip(chunks, scores, strict=True)]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_n]
