"""Self-hosted CPU embedding adapters and Kaggle parity verification."""

from ai_service.infrastructure.embedding.qwen3_embedder import (
    QWEN3_QUERY_INSTRUCTION,
    FakeEmbedder,
    Qwen3CpuEmbedder,
)

__all__ = [
    "QWEN3_QUERY_INSTRUCTION",
    "FakeEmbedder",
    "Qwen3CpuEmbedder",
]
