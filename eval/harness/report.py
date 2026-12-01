"""Multi-run report aggregator (Step 8: Markdown/CSV tables with run_id per cell)."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class RunSummary:
    """Loaded summary of a completed run directory."""

    run_id: str
    ablation_id: str
    suite: str
    split: str
    metrics: dict[str, Any]
    config: dict[str, Any]


def load_run_summary(run_dir: Path) -> RunSummary:
    """Load config.yaml and metrics.json from a single run directory."""
    metrics_path = run_dir / "metrics.json"
    config_path = run_dir / "config.yaml"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.json in {run_dir}")

    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    run_id = str(metrics_payload.get("run_id") or run_dir.name)
    metrics = dict(metrics_payload.get("metrics", {}))

    config: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            config = loaded

    return RunSummary(
        run_id=run_id,
        ablation_id=str(config.get("ablation_id", "unknown")),
        suite=str(config.get("suite", "unknown")),
        split=str(config.get("split", "unknown")),
        metrics=metrics,
        config=config,
    )


def discover_run_dirs(runs_dir: Path) -> list[Path]:
    """Return sorted run subdirectories containing metrics.json."""
    if not runs_dir.exists():
        return []
    return sorted(
        p for p in runs_dir.iterdir() if p.is_dir() and (p / "metrics.json").exists()
    )


def _format_cell(value: Any, run_id: str) -> str:
    if value is None:
        return f"- [{run_id}]"
    if isinstance(value, float):
        return f"{value:.4f} [{run_id}]"
    return f"{value} [{run_id}]"


def aggregate_runs(
    run_dirs: Sequence[Path],
    metric_keys: Sequence[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Load multiple runs and return (resolved_metric_keys, rows)."""
    summaries = [load_run_summary(d) for d in run_dirs]
    if metric_keys is not None:
        keys = list(metric_keys)
    else:
        seen: set[str] = set()
        keys = []
        for s in summaries:
            for k in sorted(s.metrics.keys()):
                if k not in seen:
                    seen.add(k)
                    keys.append(k)

    rows: list[dict[str, Any]] = []
    for s in summaries:
        row: dict[str, Any] = {
            "ablation_id": s.ablation_id,
            "suite": s.suite,
            "split": s.split,
            "run_id": s.run_id,
        }
        for k in keys:
            row[k] = s.metrics.get(k)
        rows.append(row)
    return keys, rows


def render_markdown_table(
    rows: Sequence[Mapping[str, Any]],
    metric_keys: Sequence[str],
) -> str:
    """Render a Markdown table where every metric cell is tagged with [run_id]."""
    headers = ["ablation_id", "suite", "split", "run_id", *metric_keys]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        run_id = str(row["run_id"])
        cells = [
            str(row.get("ablation_id", "")),
            str(row.get("suite", "")),
            str(row.get("split", "")),
            f"`{run_id}`",
        ]
        for k in metric_keys:
            cells.append(_format_cell(row.get(k), run_id))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_csv(
    rows: Sequence[Mapping[str, Any]],
    metric_keys: Sequence[str],
) -> str:
    """Render a CSV report where every metric cell is tagged with [run_id]."""
    buf = io.StringIO()
    headers = ["ablation_id", "suite", "split", "run_id", *metric_keys]
    writer = csv.DictWriter(buf, fieldnames=headers)
    writer.writeheader()
    for row in rows:
        run_id = str(row["run_id"])
        out_row: dict[str, str] = {
            "ablation_id": str(row.get("ablation_id", "")),
            "suite": str(row.get("suite", "")),
            "split": str(row.get("split", "")),
            "run_id": run_id,
        }
        for k in metric_keys:
            out_row[k] = _format_cell(row.get(k), run_id)
        writer.writerow(out_row)
    return buf.getvalue()
