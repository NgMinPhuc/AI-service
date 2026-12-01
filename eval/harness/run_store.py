"""Immutable evaluation run storage (Step 1: eval/runs/<run_id>/)."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

LLM_USAGE_COLUMNS: tuple[str, ...] = (
    "item_id",
    "model_id",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_ms",
)


class RunExistsError(FileExistsError):
    """Raised when attempting to create an evaluation run whose directory already exists."""


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a deterministic 8-char SHA-256 hex digest of a config mapping."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def get_git_sha(repo_dir: Path | None = None) -> str:
    """Return the 7-char short git commit SHA, or 'nogit' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=7", "HEAD"],
            cwd=str(repo_dir) if repo_dir is not None else None,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = proc.stdout.strip()
        return sha if sha else "nogit"
    except (OSError, subprocess.SubprocessError):
        return "nogit"


def make_run_id(
    config: Mapping[str, Any],
    *,
    date_str: str | None = None,
    git_sha: str | None = None,
    prefix: str | None = None,
) -> str:
    """Construct a deterministic run_id from date + git sha + config hash."""
    date_part = date_str or datetime.now(UTC).strftime("%Y%m%d")
    sha_part = git_sha or get_git_sha()
    cfg_hash = compute_config_hash(config)
    base = f"{date_part}_{sha_part}_{cfg_hash}"
    if prefix:
        return f"{prefix}_{base}"
    return base


def _collect_env_text(git_sha: str) -> str:
    lines = [
        f"timestamp_utc={datetime.now(UTC).isoformat()}",
        f"git_sha={git_sha}",
        f"python={sys.version.replace(chr(10), ' ')}",
        f"platform={platform.platform()}",
    ]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class RunContext:
    """Handle to an initialized, non-overwritable evaluation run directory."""

    run_id: str
    run_dir: Path

    @property
    def config_path(self) -> Path:
        return self.run_dir / "config.yaml"

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.json"

    @property
    def predictions_path(self) -> Path:
        return self.run_dir / "predictions.jsonl"

    @property
    def llm_usage_path(self) -> Path:
        return self.run_dir / "llm_usage.csv"

    @property
    def env_path(self) -> Path:
        return self.run_dir / "env.txt"

    def write_metrics(self, metrics: Mapping[str, Any]) -> Path:
        payload = {"run_id": self.run_id, "metrics": dict(metrics)}
        self.metrics_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return self.metrics_path

    def write_predictions(self, records: Sequence[Mapping[str, Any]]) -> Path:
        with self.predictions_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(dict(rec), ensure_ascii=False, sort_keys=True) + "\n")
        return self.predictions_path

    def write_llm_usage(self, rows: Sequence[Mapping[str, Any]]) -> Path:
        with self.llm_usage_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=LLM_USAGE_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "item_id": row.get("item_id", ""),
                        "model_id": row.get("model_id", ""),
                        "input_tokens": row.get("input_tokens", 0),
                        "output_tokens": row.get("output_tokens", 0),
                        "cost_usd": row.get("cost_usd", 0.0),
                        "latency_ms": row.get("latency_ms", 0.0),
                    }
                )
        return self.llm_usage_path


class RunStore:
    """Creates and manages immutable run directories under eval/runs/<run_id>/."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir

    def create_run(
        self,
        config: Mapping[str, Any],
        *,
        run_id: str | None = None,
        date_str: str | None = None,
        git_sha: str | None = None,
        prefix: str | None = None,
    ) -> RunContext:
        """Create a new run directory and write config.yaml, env.txt, and empty artifacts.

        Never overwrites an existing run directory; raises RunExistsError instead.
        """
        resolved_sha = git_sha or get_git_sha()
        resolved_id = run_id or make_run_id(
            config,
            date_str=date_str,
            git_sha=resolved_sha,
            prefix=prefix,
        )
        run_dir = self.runs_dir / resolved_id
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        try:
            run_dir.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise RunExistsError(
                f"Refusing to overwrite existing eval run directory: {run_dir}"
            ) from exc

        ctx = RunContext(run_id=resolved_id, run_dir=run_dir)
        ctx.config_path.write_text(
            yaml.safe_dump(dict(config), sort_keys=True, allow_unicode=True),
            encoding="utf-8",
        )
        ctx.env_path.write_text(_collect_env_text(resolved_sha), encoding="utf-8")
        ctx.write_predictions(())
        ctx.write_llm_usage(())
        return ctx
