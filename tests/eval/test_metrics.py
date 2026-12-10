"""Unit tests for retrieval, classification, and guard metrics (hand-calculated values)."""

from __future__ import annotations

import math

import pytest

from eval.metrics.classification import cohens_kappa, guard_metrics, macro_f1, percentile
from eval.metrics.retrieval import dcg_at_k, evaluate_retrieval_batch, ndcg_at_k, recall_at_k


def test_ndcg_at_5_matches_hand_calculation_graded() -> None:
    # Graded relevance: d1=3, d2=2, d3=1.
    # Retrieved order: [d3, d1, d4, d2, d5]
    # DCG@5 = (2^1-1)/log2(2) + (2^3-1)/log2(3) + 0 + (2^2-1)/log2(5) + 0
    #       = 1/1 + 7/log2(3) + 3/log2(5)
    # Ideal order: [3, 2, 1]
    # IDCG@5 = (2^3-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4)
    #        = 7/1 + 3/log2(3) + 1/2
    relevance = {"d1": 3.0, "d2": 2.0, "d3": 1.0}
    retrieved = ["d3", "d1", "d4", "d2", "d5"]

    expected_dcg = 1.0 / math.log2(2) + 7.0 / math.log2(3) + 3.0 / math.log2(5)
    expected_idcg = 7.0 / math.log2(2) + 3.0 / math.log2(3) + 1.0 / math.log2(4)
    expected_ndcg = expected_dcg / expected_idcg

    assert dcg_at_k(retrieved, relevance, 5) == pytest.approx(expected_dcg, rel=1e-9)
    assert ndcg_at_k(retrieved, relevance, 5) == pytest.approx(expected_ndcg, rel=1e-9)


def test_ndcg_deduplicates_repeated_retrieved_ids() -> None:
    relevance = {"d1": 1.0, "d2": 1.0}
    # Second occurrence of d1 should not earn extra gain.
    retrieved = ["d1", "d1", "d2"]
    expected_dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    expected_idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(retrieved, relevance, 5) == pytest.approx(
        expected_dcg / expected_idcg, rel=1e-9
    )


def test_recall_at_k_and_batch_aggregation() -> None:
    assert recall_at_k(["a", "b", "c"], {"a", "c", "d"}, k=2) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "b", "c"], {"a", "c", "d"}, k=3) == pytest.approx(2 / 3)

    batch = [
        {"retrieved_ids": ["a", "b", "c"], "gold_ids": ["a", "c"]},
        {"retrieved_ids": ["x", "y", "z"], "gold_ids": ["a"]},
    ]
    metrics = evaluate_retrieval_batch(batch, latencies_ms=[10.0, 20.0])
    assert metrics["recall_at_5"] == pytest.approx(0.5)
    assert metrics["recall_at_20"] == pytest.approx(0.5)
    assert metrics["p95_ms"] == pytest.approx(19.5)


def test_cohens_kappa_matches_hand_calculation() -> None:
    # 20 items, binary labels {A, B}:
    # Confusion matrix:
    #        pred A  pred B
    # true A   8       2     (total true A = 10 -> 0.5)
    # true B   1       9     (total true B = 10 -> 0.5)
    # total pred A = 9 (0.45), pred B = 11 (0.55)
    # p_o = (8 + 9) / 20 = 0.85
    # p_e = 0.5*0.45 + 0.5*0.55 = 0.50
    # kappa = (0.85 - 0.50) / (1 - 0.50) = 0.70
    y_true = ["A"] * 10 + ["B"] * 10
    y_pred = ["A"] * 8 + ["B"] * 2 + ["A"] * 1 + ["B"] * 9

    assert cohens_kappa(y_true, y_pred) == pytest.approx(0.70, rel=1e-9)


def test_macro_f1_and_guard_metrics() -> None:
    y_true = ["correct", "correct", "partial", "incorrect"]
    y_pred = ["correct", "partial", "partial", "incorrect"]
    # correct: tp=1, fp=0, fn=1 -> f1 = 2/3
    # partial: tp=1, fp=1, fn=0 -> f1 = 2/3
    # incorrect: tp=1, fp=0, fn=0 -> f1 = 1.0
    # macro = (2/3 + 2/3 + 1.0) / 3 = 7/9
    assert macro_f1(y_true, y_pred) == pytest.approx(7.0 / 9.0, rel=1e-9)

    gm = guard_metrics(
        y_true_block=[True, True, True, False, False],
        y_pred_block=[True, True, False, True, False],
        latencies_ms=[5.0, 10.0, 15.0, 20.0, 25.0],
    )
    assert gm["tpr"] == pytest.approx(2.0 / 3.0)
    assert gm["fpr"] == pytest.approx(0.5)
    assert gm["p95_ms"] == pytest.approx(percentile([5.0, 10.0, 15.0, 20.0, 25.0], 95.0))
