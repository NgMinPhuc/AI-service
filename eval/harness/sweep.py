"""Parameter sweep runner on dev split (Step 7: strictly blocks test split)."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from eval.harness.runners import EvalConfig, RunResult, run_ablation


class TestSplitForbiddenError(ValueError):
    """Raised when attempting to run a parameter sweep on a test split."""

    __test__ = False


@dataclass(frozen=True)
class SweepEntry:
    """Single point in a parameter sweep."""

    params: dict[str, Any]
    result: RunResult
    metric_value: float


@dataclass(frozen=True)
class SweepResult:
    """Aggregated outcome of a parameter sweep."""

    metric_key: str
    best: SweepEntry
    entries: tuple[SweepEntry, ...]


def _assert_not_test_split(split: str) -> None:
    normalized = split.strip().lower()
    if normalized == "test" or "test" in normalized.split("_") or "test" in normalized.split("-"):
        raise TestSplitForbiddenError(
            f"Parameter sweeps are strictly forbidden on test split (got split={split!r}). "
            "Tune hyperparameters on 'dev' and lock them before running final test evaluation."
        )


def run_parameter_sweep(
    base_config: EvalConfig,
    param_grid: Mapping[str, Sequence[Any]],
    dataset: Sequence[Mapping[str, Any]],
    *,
    runs_dir: Path,
    metric_key: str,
    higher_is_better: bool = True,
    adapter: Callable[[Mapping[str, Any], EvalConfig], Mapping[str, Any]] | None = None,
    date_str: str | None = None,
    git_sha: str | None = None,
) -> SweepResult:
    """Sweep all combinations in param_grid on a non-test split and return the best config."""
    _assert_not_test_split(base_config.split)
    if not param_grid:
        raise ValueError("param_grid must contain at least one parameter to sweep")

    keys = sorted(param_grid.keys())
    value_lists = [list(param_grid[k]) for k in keys]
    if any(len(vals) == 0 for vals in value_lists):
        raise ValueError("Every parameter in param_grid must have at least one candidate value")

    entries: list[SweepEntry] = []
    for combo in itertools.product(*value_lists):
        override = dict(zip(keys, combo, strict=True))
        merged_params = {**base_config.params, **override}
        cfg = replace(base_config, params=merged_params)
        res = run_ablation(
            cfg,
            dataset,
            runs_dir=runs_dir,
            adapter=adapter,
            date_str=date_str,
            git_sha=git_sha,
        )
        if metric_key not in res.metrics:
            raise KeyError(
                f"Metric {metric_key!r} not found in run {res.run_id} "
                f"(available: {sorted(res.metrics.keys())})"
            )
        entries.append(
            SweepEntry(
                params=override,
                result=res,
                metric_value=float(res.metrics[metric_key]),
            )
        )

    best = (
        max(entries, key=lambda e: e.metric_value)
        if higher_is_better
        else min(entries, key=lambda e: e.metric_value)
    )
    return SweepResult(metric_key=metric_key, best=best, entries=tuple(entries))
