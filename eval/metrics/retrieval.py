"""Retrieval ranking metrics (Recall@k, DCG@k, nDCG@k) for ablations A1-A4."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

from eval.metrics.classification import percentile


def recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Collection[str],
    k: int,
) -> float:
    """Compute Recall@k over unique retrieved IDs in the top-k prefix."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if not gold_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for gid in gold_ids if gid in top_k)
    return hits / len(gold_ids)


def dcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain at k using (2^rel - 1) / log2(rank + 1)."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    total = 0.0
    seen: set[str] = set()
    for rank_idx, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in seen:
            continue
        seen.add(doc_id)
        rel = float(relevance.get(doc_id, 0.0))
        if rel > 0.0:
            total += (2.0**rel - 1.0) / math.log2(rank_idx + 1)
    return total


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance: Mapping[str, float],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain at k."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    ideal_rels = sorted((float(v) for v in relevance.values() if v > 0.0), reverse=True)[:k]
    if not ideal_rels:
        return 0.0
    idcg: float = sum(
        (2.0**rel - 1.0) / math.log2(rank_idx + 1)
        for rank_idx, rel in enumerate(ideal_rels, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return float(dcg_at_k(retrieved_ids, relevance, k) / idcg)


def evaluate_retrieval_batch(
    results: Sequence[Mapping[str, object]],
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, float]:
    """Aggregate Recall@20, nDCG@5, and Recall@5 over a batch of retrieval predictions.

    Each item in ``results`` should contain:
    - ``retrieved_ids``: sequence of retrieved chunk IDs
    - ``gold_ids``: collection of gold chunk IDs (or ``relevance`` mapping)
    - optional ``relevance``: mapping of chunk_id -> graded relevance (defaults to 1.0 per gold_id)
    """
    if not results:
        metrics: dict[str, float] = {
            "recall_at_20": 0.0,
            "ndcg_at_5": 0.0,
            "recall_at_5": 0.0,
            "count": 0.0,
        }
        if latencies_ms is not None:
            metrics["p95_ms"] = 0.0
        return metrics

    r20_vals: list[float] = []
    ndcg5_vals: list[float] = []
    r5_vals: list[float] = []

    for row in results:
        raw_retrieved = row.get("retrieved_ids", ())
        retrieved = [str(x) for x in raw_retrieved] if isinstance(raw_retrieved, Sequence) else []

        raw_rel = row.get("relevance")
        if isinstance(raw_rel, Mapping):
            relevance = {str(k): float(v) for k, v in raw_rel.items()}
            gold_ids = [k for k, v in relevance.items() if v > 0.0]
        else:
            raw_gold = row.get("gold_ids", ())
            gold_ids = [str(x) for x in raw_gold] if isinstance(raw_gold, Sequence) else []
            relevance = {gid: 1.0 for gid in gold_ids}

        r20_vals.append(recall_at_k(retrieved, gold_ids, 20))
        ndcg5_vals.append(ndcg_at_k(retrieved, relevance, 5))
        r5_vals.append(recall_at_k(retrieved, gold_ids, 5))

    n = len(results)
    out: dict[str, float] = {
        "recall_at_20": sum(r20_vals) / n,
        "ndcg_at_5": sum(ndcg5_vals) / n,
        "recall_at_5": sum(r5_vals) / n,
        "count": float(n),
    }
    if latencies_ms is not None:
        out["p95_ms"] = percentile(latencies_ms, 95.0)
    return out
