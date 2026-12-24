"""Unit tests for Qwen3CpuEmbedder warmup, bulk batching, priority gate, and cancellation."""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np
import pytest

from ai_service.infrastructure.config import Settings
from ai_service.infrastructure.cpu_priority import CpuPriorityGate
from ai_service.infrastructure.embedding.qwen3_embedder import (
    Qwen3CpuEmbedder,
    truncate_and_normalize,
)


class _StubModel:
    def __init__(
        self,
        *,
        sleep_s: float = 0.0,
        dim: int = 16,
        on_encode_start: threading.Event | None = None,
        fail_on_call: bool = False,
    ) -> None:
        self.encode_calls: list[list[str]] = []
        self._sleep_s = sleep_s
        self._dim = dim
        self._on_encode_start = on_encode_start
        self._fail_on_call = fail_on_call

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
        if self._on_encode_start is not None:
            self._on_encode_start.set()
        if self._sleep_s > 0.0:
            time.sleep(self._sleep_s)
        if self._fail_on_call:
            raise RuntimeError("encode failed")
        rows = []
        for text in texts:
            vec = np.zeros(self._dim, dtype=np.float32)
            vec[0] = float(len(text) + 1)
            vec[1] = float(sum(ord(ch) for ch in text) % 97 + 1)
            rows.append(vec)
        return np.stack(rows, axis=0)


def _make_embedder(
    stub: _StubModel,
    *,
    dim: int = 8,
    bulk_batch_size: int = 4,
    priority_gate: CpuPriorityGate | None = None,
) -> Qwen3CpuEmbedder:
    embedder = Qwen3CpuEmbedder(
        "/tmp/fake-model",
        dim=dim,
        bulk_batch_size=bulk_batch_size,
        priority_gate=priority_gate,
    )
    embedder._model = stub
    return embedder


def test_warmup_loads_and_encodes_dummy_text() -> None:
    embedder = Qwen3CpuEmbedder("/tmp/fake-model", dim=8)
    stub = _StubModel(dim=16)
    loaded = False

    def _fake_load() -> None:
        nonlocal loaded
        loaded = True
        embedder._model = stub

    embedder.load = _fake_load  # type: ignore[method-assign]

    embedder.warmup()

    assert loaded is True
    assert stub.encode_calls == [["warmup"]]


@pytest.mark.asyncio
async def test_bulk_embed_preserves_original_order_and_vectors_for_mixed_lengths() -> None:
    texts = [
        "a very long passage about distributed databases and consensus",
        "hi",
        "medium length passage",
        "x",
        "another long passage with several words in it",
        "short",
    ]
    stub = _StubModel(dim=16)
    embedder = _make_embedder(stub, dim=8, bulk_batch_size=2)

    vectors = await embedder.embed_texts(texts)

    # Expected: same vectors as single-shot encode + truncate_and_normalize
    ref_stub = _StubModel(dim=16)
    expected = [row.tolist() for row in truncate_and_normalize(ref_stub.encode(texts), dim=8)]

    assert len(vectors) == len(texts)
    for got, exp in zip(vectors, expected, strict=True):
        assert got == pytest.approx(exp, abs=1e-6)

    # Batches were sent in ascending length order, size <= bulk_batch_size
    assert all(len(call) <= 2 for call in stub.encode_calls)
    flattened = [t for call in stub.encode_calls for t in call]
    assert [len(t) for t in flattened] == sorted(len(t) for t in texts)


@pytest.mark.asyncio
async def test_interactive_call_preempts_ten_batch_bulk_call() -> None:
    batch_started = threading.Event()
    gate = CpuPriorityGate(max_bulk_wait_seconds=2.0)
    stub = _StubModel(sleep_s=0.04, dim=16, on_encode_start=batch_started)
    embedder = _make_embedder(stub, dim=8, bulk_batch_size=2, priority_gate=gate)

    # 20 texts with bulk_batch_size=2 -> 10 bulk batches
    bulk_texts = [f"passage {i} " + ("x" * (i % 5)) for i in range(20)]
    bulk_task = asyncio.create_task(embedder.embed_texts(bulk_texts))

    # Wait until the first bulk batch has entered encode()
    assert await asyncio.to_thread(batch_started.wait, 2.0)

    interactive_vec = await embedder.embed_query("interactive interview question")
    calls_when_interactive_finished = len(stub.encode_calls)

    bulk_vecs = await bulk_task

    assert len(interactive_vec) == 8
    assert len(bulk_vecs) == 20
    # Interactive finished after at most ~1-2 bulk batches (plus itself), nowhere near all 10
    assert calls_when_interactive_finished <= 3
    assert gate.interactive_count == 0


@pytest.mark.asyncio
async def test_bulk_progresses_under_constant_interactive_load() -> None:
    gate = CpuPriorityGate(max_bulk_wait_seconds=0.05)
    stub = _StubModel(sleep_s=0.005, dim=16)
    embedder = _make_embedder(stub, dim=8, bulk_batch_size=2, priority_gate=gate)

    stop_interactive = threading.Event()
    entered_interactive = threading.Event()

    def _hold_interactive() -> None:
        with gate.interactive():
            entered_interactive.set()
            stop_interactive.wait(timeout=2.0)

    holder = threading.Thread(target=_hold_interactive, daemon=True)
    holder.start()
    try:
        assert entered_interactive.wait(timeout=1.0)
        started = time.monotonic()
        vectors = await embedder.embed_texts(["a", "bb", "ccc", "dddd"])
        elapsed = time.monotonic() - started
        assert len(vectors) == 4
        # 2 batches * 0.05s bounded wait -> completes well under 1.0s
        assert elapsed < 1.0
    finally:
        stop_interactive.set()
        holder.join(timeout=1.0)

    assert gate.interactive_count == 0


@pytest.mark.asyncio
async def test_exception_in_encode_deregisters_interactive_gate() -> None:
    gate = CpuPriorityGate()
    stub = _StubModel(dim=16, fail_on_call=True)
    embedder = _make_embedder(stub, dim=8, priority_gate=gate)

    with pytest.raises(RuntimeError, match="encode failed"):
        await embedder.embed_query("failing query")

    assert gate.interactive_count == 0


@pytest.mark.asyncio
async def test_cancellation_stops_remaining_bulk_batches() -> None:
    batch_started = threading.Event()
    gate = CpuPriorityGate()
    stub = _StubModel(sleep_s=0.05, dim=16, on_encode_start=batch_started)
    embedder = _make_embedder(stub, dim=8, bulk_batch_size=2, priority_gate=gate)

    bulk_texts = [f"passage {i}" for i in range(20)]  # 10 batches
    task = asyncio.create_task(embedder.embed_texts(bulk_texts))

    assert await asyncio.to_thread(batch_started.wait, 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Allow the in-flight batch thread to exit cleanly
    await asyncio.sleep(0.1)
    assert len(stub.encode_calls) <= 2


def test_config_batch_size_defaults() -> None:
    cfg = Settings(_env_file=None, APP_ENV="dev")  # type: ignore[call-arg]
    assert cfg.rerank_batch_size == 16
    assert cfg.embed_bulk_batch_size == 4
