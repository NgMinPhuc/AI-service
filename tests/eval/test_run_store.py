"""Unit tests for immutable RunStore: deterministic run_id, required files, no overwrite."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.harness.run_store import RunExistsError, RunStore, make_run_id


def test_run_id_is_deterministic_across_key_ordering() -> None:
    cfg_a = {"ablation_id": "A1", "params": {"rerank": True, "rrf_k": 60}}
    cfg_b = {"params": {"rrf_k": 60, "rerank": True}, "ablation_id": "A1"}

    id_a = make_run_id(cfg_a, date_str="20261201", git_sha="abc1234", prefix="a1")
    id_b = make_run_id(cfg_b, date_str="20261201", git_sha="abc1234", prefix="a1")

    assert id_a == id_b
    assert id_a.startswith("a1_20261201_abc1234_")


def test_run_store_writes_all_required_artifacts_and_blocks_overwrite(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    cfg = {"ablation_id": "A1", "suite": "retrieval", "split": "dev", "params": {"rrf_k": 60}}

    ctx = store.create_run(cfg, date_str="20261201", git_sha="deadbee", prefix="a1")
    ctx.write_metrics({"ndcg_at_5": 0.8125})
    ctx.write_predictions([{"item_id": "q1", "retrieved_ids": ["c1"]}])
    ctx.write_llm_usage(
        [
            {
                "item_id": "q1",
                "model_id": "claude-haiku",
                "input_tokens": 100,
                "output_tokens": 20,
                "cost_usd": 0.001,
                "latency_ms": 120.0,
            }
        ]
    )

    assert ctx.config_path.exists()
    assert ctx.metrics_path.exists()
    assert ctx.predictions_path.exists()
    assert ctx.llm_usage_path.exists()
    assert ctx.env_path.exists()

    saved_metrics = json.loads(ctx.metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["run_id"] == ctx.run_id
    assert saved_metrics["metrics"]["ndcg_at_5"] == pytest.approx(0.8125)

    # Attempting to create the same run again must raise RunExistsError (never overwrite).
    with pytest.raises(RunExistsError):
        store.create_run(cfg, date_str="20261201", git_sha="deadbee", prefix="a1")
