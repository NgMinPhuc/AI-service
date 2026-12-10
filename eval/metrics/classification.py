"""Classification, agreement (Cohen's kappa), latency, and guard metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence


def cohens_kappa(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> float:
    """Compute unweighted Cohen's kappa between two label sequences."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} vs {len(y_pred)}")
    n = len(y_true)
    if n == 0:
        return 0.0

    label_set = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    observed_agree = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == b)
    p_o = observed_agree / n

    p_e = 0.0
    for lbl in label_set:
        c_true = sum(1 for a in y_true if a == lbl)
        c_pred = sum(1 for b in y_pred if b == lbl)
        p_e += (c_true / n) * (c_pred / n)

    if math.isclose(1.0 - p_e, 0.0, abs_tol=1e-12):
        return 1.0 if math.isclose(p_o, 1.0, abs_tol=1e-12) else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def per_label_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute F1 score for each label."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: {len(y_true)} vs {len(y_pred)}")
    label_list = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    scores: dict[str, float] = {}
    for lbl in label_list:
        tp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == lbl and b == lbl)
        fp = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a != lbl and b == lbl)
        fn = sum(1 for a, b in zip(y_true, y_pred, strict=True) if a == lbl and b != lbl)
        denom = 2 * tp + fp + fn
        scores[lbl] = (2.0 * tp / denom) if denom > 0 else 0.0
    return scores


def macro_f1(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> float:
    """Compute unweighted macro-averaged F1 across labels."""
    scores = per_label_f1(y_true, y_pred, labels=labels)
    if not scores:
        return 0.0
    return sum(scores.values()) / len(scores)


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile (0..100)."""
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def guard_metrics(
    y_true_block: Sequence[bool],
    y_pred_block: Sequence[bool],
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute guard TPR (% malicious blocked), FPR (% valid wrongly blocked), and p95."""
    if len(y_true_block) != len(y_pred_block):
        raise ValueError(f"Length mismatch: {len(y_true_block)} vs {len(y_pred_block)}")
    tp = sum(1 for t, p in zip(y_true_block, y_pred_block, strict=True) if t and p)
    fn = sum(1 for t, p in zip(y_true_block, y_pred_block, strict=True) if t and not p)
    fp = sum(1 for t, p in zip(y_true_block, y_pred_block, strict=True) if not t and p)
    tn = sum(1 for t, p in zip(y_true_block, y_pred_block, strict=True) if not t and not p)

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    out: dict[str, float] = {
        "tpr": tpr,
        "fpr": fpr,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
    }
    if latencies_ms is not None:
        out["p95_ms"] = percentile(latencies_ms, 95.0)
    return out
