"""Self-hosted Qwen3-Embedding-0.6B CPU embedder with Matryoshka truncation + L2 normalization."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ai_service.infrastructure.cpu_priority import CpuPriorityGate

QWEN3_QUERY_INSTRUCTION = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
    "Query: "
)


def truncate_and_normalize(vectors: np.ndarray, dim: int = 512) -> np.ndarray:
    """Apply Matryoshka truncation to `dim` dimensions followed by L2 normalization."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.shape[1] < dim:
        raise ValueError(f"Embedding dim {arr.shape[1]} is smaller than requested dim {dim}")
    truncated = arr[:, :dim]
    norms = np.linalg.norm(truncated, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return truncated / norms


class Qwen3CpuEmbedder:
    """Loads Qwen3-Embedding-0.6B once on CPU, truncates to 512d, and L2-normalizes.

    Documents are embedded WITHOUT instruction (matching Kaggle notebook);
    queries are prefixed with `QWEN3_QUERY_INSTRUCTION`.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        dim: int = 512,
        batch_size: int = 32,
        bulk_batch_size: int = 4,
        max_seq_length: int = 1024,
        model_id: str | None = None,
        priority_gate: CpuPriorityGate | None = None,
    ) -> None:
        if bulk_batch_size < 1:
            raise ValueError("bulk_batch_size must be >= 1")
        self._model_path = str(model_path)
        self._dim = dim
        self._batch_size = batch_size
        self._bulk_batch_size = bulk_batch_size
        self._max_seq_length = max_seq_length
        self._model_id = model_id or f"qwen3-0.6b-d{dim}"
        self._priority_gate = priority_gate
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dim

    def load(self) -> None:
        """Load the SentenceTransformer model once into CPU memory (thread-safe)."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self._model_path, device="cpu")
            model.max_seq_length = self._max_seq_length
            self._model = model

    def warmup(self) -> None:
        """Load the model and run a dummy encode to warm up CPU inference."""
        self.load()
        self._encode_sync(["warmup"])

    def _encode_sync(
        self,
        texts: list[str],
        cancel_event: threading.Event | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        self.load()

        if len(texts) == 1:
            gate_ctx = (
                self._priority_gate.interactive()
                if self._priority_gate is not None
                else contextlib.nullcontext()
            )
            with gate_ctx, self._infer_lock:
                raw = self._model.encode(
                    texts,
                    batch_size=self._batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
            normed = truncate_and_normalize(raw, dim=self._dim)
            return [row.tolist() for row in normed]

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        results: list[list[float]] = [[] for _ in range(len(texts))]
        step = self._bulk_batch_size

        for start in range(0, len(order), step):
            if cancel_event is not None and cancel_event.is_set():
                return []
            if self._priority_gate is not None:
                self._priority_gate.wait_for_turn()
            if cancel_event is not None and cancel_event.is_set():
                return []

            batch_indices = order[start : start + step]
            batch_texts = [texts[i] for i in batch_indices]
            with self._infer_lock:
                raw = self._model.encode(
                    batch_texts,
                    batch_size=len(batch_texts),
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
            normed = truncate_and_normalize(raw, dim=self._dim)
            for orig_idx, row in zip(batch_indices, normed, strict=True):
                results[orig_idx] = row.tolist()

        return results

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed document/passage texts (no instruction prefix)."""
        cancel_event = threading.Event()
        try:
            return await asyncio.to_thread(self._encode_sync, list(texts), cancel_event)
        except asyncio.CancelledError:
            cancel_event.set()
            raise

    async def embed_query(self, query: str) -> list[float]:
        """Embed a search query with the Qwen3 instruction prefix."""
        prefixed = f"{QWEN3_QUERY_INSTRUCTION}{query}"
        vectors = await asyncio.to_thread(self._encode_sync, [prefixed])
        return vectors[0]


class FakeEmbedder:
    """Deterministic hash-based L2-normalized embedder for dev/CI (EMBED_FAKE=1)."""

    def __init__(self, *, dim: int = 512, model_id: str = "fake-qwen3-d512") -> None:
        self._dim = dim
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self._dim:
            digest = hashlib.sha256(f"{text}:{counter}".encode()).digest()
            for idx in range(0, len(digest), 2):
                if len(values) >= self._dim:
                    break
                raw_int = int.from_bytes(digest[idx : idx + 2], "big")
                values.append((raw_int / 32767.5) - 1.0)
            counter += 1
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._embed_one(f"{QWEN3_QUERY_INSTRUCTION}{query}")
