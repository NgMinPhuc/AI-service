"""Unit tests for Qwen3CpuEmbedder warmup."""

from __future__ import annotations

import numpy as np

from ai_service.infrastructure.embedding.qwen3_embedder import Qwen3CpuEmbedder


class _StubModel:
    def __init__(self) -> None:
        self.encode_calls: list[list[str]] = []

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.encode_calls.append(list(texts))
        return np.ones((len(texts), 512), dtype=np.float32)


def test_warmup_loads_and_encodes_dummy_text() -> None:
    embedder = Qwen3CpuEmbedder("/tmp/fake-model", dim=512)
    stub = _StubModel()
    loaded = False

    def _fake_load() -> None:
        nonlocal loaded
        loaded = True
        embedder._model = stub

    embedder.load = _fake_load  # type: ignore[method-assign]

    embedder.warmup()

    assert loaded is True
    assert stub.encode_calls == [["warmup"]]
