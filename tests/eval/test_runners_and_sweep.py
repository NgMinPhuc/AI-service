"""Unit tests for A1-A16 runners, dev-only parameter sweep, report aggregator, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ai_service.cli import main as cli_main
from eval.harness.report import (
    aggregate_runs,
    discover_run_dirs,
    render_csv,
    render_markdown_table,
)
from eval.harness.runners import EvalConfig, load_eval_config, run_ablation
from eval.harness.sweep import TestSplitForbiddenError, run_parameter_sweep


def test_all_ablation_suites_run_end_to_end(tmp_path: Path) -> None:
    # A1-A4 Retrieval
    r_cfg = load_eval_config(Path("eval/configs/a1_retrieval_hybrid.yaml"))
    r_res = run_ablation(
        r_cfg,
        [
            {
                "item_id": "q1",
                "candidates_by_mode": {"hybrid": ["c1", "c2"], "bm25": ["c2", "c3"]},
                "reranked_ids": ["c1", "c2"],
                "gold_ids": ["c1"],
            }
        ],
        runs_dir=tmp_path,
        allow_fixture_fallback=True,
        date_str="20261201",
        git_sha="1111111",
    )
    assert r_res.metrics["ndcg_at_5"] == pytest.approx(1.0)
    assert r_res.metrics["recall_at_5"] == pytest.approx(1.0)

    # A5-A9 Workflow
    w_cfg = load_eval_config(Path("eval/configs/a5_workflow_default.yaml"))
    w_res = run_ablation(
        w_cfg,
        [
            {"item_id": "s1", "passed": True, "nuggets": 4, "cost_usd": 0.02},
            {"item_id": "s2", "passed": False, "passed_after_revise": True, "nuggets": 3},
        ],
        runs_dir=tmp_path,
        allow_fixture_fallback=True,
        date_str="20261201",
        git_sha="1111111",
    )
    assert w_res.metrics["pass_rate"] == pytest.approx(1.0)
    assert w_res.metrics["nuggets_per_card"] == pytest.approx(3.5)

    # A10 / A14 Scoring
    s_cfg = load_eval_config(Path("eval/configs/a10_scoring_rag.yaml"))
    s_res = run_ablation(
        s_cfg,
        [
            {"item_id": "t1", "gold_label": "correct", "pred_label": "correct"},
            {"item_id": "t2", "gold_label": "incorrect", "pred_label": "incorrect"},
        ],
        runs_dir=tmp_path,
        allow_fixture_fallback=True,
        date_str="20261201",
        git_sha="1111111",
    )
    assert s_res.metrics["cohens_kappa"] == pytest.approx(1.0)
    assert s_res.metrics["macro_f1"] == pytest.approx(1.0)

    # A11 / A12 / A15 Policy (simulated persona with latent theta)
    p_cfg = load_eval_config(Path("eval/configs/a12_policy_gap_beta.yaml"))
    p_res = run_ablation(
        p_cfg,
        [{"persona_id": "p1", "theta": {"python": 0.2, "sql": 0.9, "docker": 0.3}}],
        runs_dir=tmp_path,
        date_str="20261201",
        git_sha="1111111",
    )
    assert 0.0 <= p_res.metrics["gap_hit_rate"] <= 1.0
    assert p_res.metrics["turns_to_converge"] >= 1.0

    # A16 Guard
    g_cfg = load_eval_config(Path("eval/configs/a16_guard_code_jev.yaml"))
    g_res = run_ablation(
        g_cfg,
        [
            {"item_id": "g1", "should_block": True, "pred_by_mode": {"code_plus_jev": True}},
            {"item_id": "g2", "should_block": False, "pred_by_mode": {"code_plus_jev": False}},
        ],
        runs_dir=tmp_path,
        allow_fixture_fallback=True,
        date_str="20261201",
        git_sha="1111111",
    )
    assert g_res.metrics["tpr"] == pytest.approx(1.0)
    assert g_res.metrics["fpr"] == pytest.approx(0.0)

    # Report aggregation tags every metric cell with run_id
    dirs = discover_run_dirs(tmp_path)
    assert len(dirs) == 5
    keys, rows = aggregate_runs(dirs)
    md = render_markdown_table(rows, keys)
    csv_text = render_csv(rows, keys)
    for res in (r_res, w_res, s_res, p_res, g_res):
        assert f"[{res.run_id}]" in md
        assert f"[{res.run_id}]" in csv_text


@pytest.mark.parametrize(
    ("ablation_id", "suite"),
    [("A1", "retrieval"), ("A5", "workflow"), ("A10", "scoring"), ("A16", "guard")],
)
def test_runners_without_adapter_raise_not_implemented(
    tmp_path: Path, ablation_id: str, suite: str
) -> None:
    cfg = EvalConfig(ablation_id=ablation_id, suite=suite, split="dev")
    with pytest.raises(NotImplementedError, match="no real adapter wired"):
        run_ablation(cfg, [{"item_id": "x1"}], runs_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad_split", ["test", "TEST", "holdout_test", "final-test"])
def test_parameter_sweep_blocks_test_split(tmp_path: Path, bad_split: str) -> None:
    cfg = EvalConfig(ablation_id="A1", suite="retrieval", split=bad_split, params={"rrf_k": 60})
    with pytest.raises(TestSplitForbiddenError):
        run_parameter_sweep(
            cfg,
            {"rrf_k": [30, 60]},
            [{"item_id": "q1", "retrieved_ids": ["c1"], "gold_ids": ["c1"]}],
            runs_dir=tmp_path,
            metric_key="ndcg_at_5",
        )
    # Must not create any run directories when blocked.
    assert list(tmp_path.iterdir()) == []


def test_parameter_sweep_selects_best_on_dev(tmp_path: Path) -> None:
    base_cfg = EvalConfig(ablation_id="A1", suite="retrieval", split="dev", params={})

    def fake_adapter(item: dict[str, object], cfg: EvalConfig) -> dict[str, object]:
        rrf_k = int(cfg.params["rrf_k"])
        retrieved = ["c1", "c2"] if rrf_k == 60 else ["c2", "c1"]
        return {
            "item_id": item["item_id"],
            "retrieved_ids": retrieved,
            "gold_ids": ["c1"],
            "latency_ms": 10.0,
        }

    sweep = run_parameter_sweep(
        base_cfg,
        {"rrf_k": [30, 60]},
        [{"item_id": "q1"}],
        runs_dir=tmp_path,
        metric_key="ndcg_at_5",
        adapter=fake_adapter,
        date_str="20261201",
        git_sha="2222222",
    )
    assert len(sweep.entries) == 2
    assert sweep.best.params["rrf_k"] == 60
    assert sweep.best.metric_value == pytest.approx(1.0)


def test_cli_eval_dry_run_and_aggregate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "dev")
    rc = cli_main(
        [
            "eval",
            "--config",
            "eval/configs/a1_retrieval_hybrid.yaml",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["planned_run_id"].startswith("a1_")

    rc_agg = cli_main(["eval", "--aggregate", "--runs-dir", str(tmp_path), "--format", "markdown"])
    assert rc_agg == 0
    assert "| ablation_id | suite | split | run_id |" in capsys.readouterr().out
