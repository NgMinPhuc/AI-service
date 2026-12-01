"""Kaggle parity verification for CPU Qwen3-0.6B embeddings (Plan 002 Step 5)."""

from __future__ import annotations

import json
import resource
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ai_service.infrastructure.embedding.qwen3_embedder import Qwen3CpuEmbedder


@dataclass(frozen=True)
class ParityReport:
    run_id: str
    created_at: str
    model_path: str
    sample_size: int
    min_cosine: float
    mean_cosine: float
    p05_cosine: float
    passed_cosine_threshold: bool
    rss_mb: float
    p95_query_ms: float
    query_trials: int


def _current_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


async def verify_kaggle_parity(
    *,
    data_dir: Path,
    model_path: str | Path,
    sample_size: int = 200,
    seed: int = 42,
    cosine_threshold: float = 0.99,
    query_trials: int = 20,
    output_dir: Path | None = None,
    run_id: str | None = None,
) -> ParityReport:
    """Re-embed `sample_size` random chunks on CPU and compare cosine similarity vs `.npy`."""
    chunks_path = data_dir / "chunks.parquet"
    emb_path = data_dir / "emb_qwen3_0.6b_d512.npy"

    table = pq.read_table(chunks_path, columns=["heading_path", "text"])
    total = table.num_rows
    n = min(sample_size, total)

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(total, size=n, replace=False))

    headings = table["heading_path"].to_pylist()
    texts = table["text"].to_pylist()
    index_texts = [f"{headings[int(i)]}\n\n{texts[int(i)]}" for i in indices]

    ref_mmap = np.load(emb_path, mmap_mode="r")
    ref_vecs = np.asarray(ref_mmap[indices], dtype=np.float32)
    ref_norms = np.linalg.norm(ref_vecs, axis=1, keepdims=True)
    ref_vecs = (ref_vecs / np.where(ref_norms == 0.0, np.float32(1.0), ref_norms)).astype(
        np.float32
    )

    embedder = Qwen3CpuEmbedder(model_path, dim=512)
    embedder.load()
    cpu_vecs = np.asarray(await embedder.embed_texts(index_texts), dtype=np.float32)

    cosines = np.sum(ref_vecs * cpu_vecs, axis=1)
    min_cos = float(np.min(cosines))
    mean_cos = float(np.mean(cosines))
    p05_cos = float(np.percentile(cosines, 5))

    # Measure p95 latency for 1-query embedding
    latencies_ms: list[float] = []
    for i in range(query_trials):
        t0 = time.perf_counter()
        await embedder.embed_query(f"Explain Python GIL and multiprocessing tradeoffs #{i}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = float(np.percentile(latencies_ms, 95))
    rss_mb = _current_rss_mb()

    resolved_run_id = run_id or datetime.now(UTC).strftime("embed-parity-%Y%m%dT%H%M%SZ")
    report = ParityReport(
        run_id=resolved_run_id,
        created_at=datetime.now(UTC).isoformat(),
        model_path=str(model_path),
        sample_size=n,
        min_cosine=min_cos,
        mean_cosine=mean_cos,
        p05_cosine=p05_cos,
        passed_cosine_threshold=min_cos >= cosine_threshold,
        rss_mb=rss_mb,
        p95_query_ms=p95_ms,
        query_trials=query_trials,
    )

    if output_dir is not None:
        run_dir = output_dir / resolved_run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "embed_parity.json").write_text(
            json.dumps(asdict(report), indent=2),
            encoding="utf-8",
        )

    return report
