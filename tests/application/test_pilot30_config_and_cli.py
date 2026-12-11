"""Tests for Plan 031 pilot30 config, CardBuildReport metrics, and build-cards CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from ai_service import cli
from ai_service.application.card_build.runner import CardBuildReport
from ai_service.application.card_build.state import CardBuildConfig
from ai_service.domain.models import BuildJobStatus

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pilot30_yaml_valid_and_matches_taxonomy() -> None:
    pilot_path = REPO_ROOT / "eval" / "configs" / "pilot30.yaml"
    taxonomy_path = REPO_ROOT / "taxonomy" / "skills.yaml"

    pilot = yaml.safe_load(pilot_path.read_text(encoding="utf-8"))
    taxonomy = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8"))

    tier_b_ids = {s["id"] for s in taxonomy["skills"] if s.get("tier") == "B"}
    skills = pilot["skills"]

    assert len(skills) == 30
    assert len(set(skills)) == 30
    missing = [s for s in skills if s not in tier_b_ids]
    assert missing == [], f"Skills not in taxonomy tier B: {missing}"

    models = pilot["models"]
    assert models["l2_model_id"] == "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert models["l3_model_id"] == "openai.gpt-oss-120b-1:0"
    assert models["rerank_model_id"] == "amazon.rerank-v1:0"
    assert models["aws_region"] == "ap-southeast-2"
    assert pilot["tier"] == 1
    assert pilot["split"] == "all"


def test_card_build_config_defaults_to_haiku_45() -> None:
    cfg = CardBuildConfig()
    assert cfg.l2_model_id == "global.anthropic.claude-haiku-4-5-20251001-v1:0"


def test_card_build_report_metrics() -> None:
    report = CardBuildReport(
        job_id="job_1",
        total_targets=10,
        processed_targets=8,
        skipped_resumed=0,
        cards_created=6,
        cards_verified=6,
        cards_merged=1,
        cards_dropped=1,
        items_skipped_weak=0,
        failed_items=0,
        total_cost_usd=0.12,
        budget_exceeded=False,
        status=BuildJobStatus.COMPLETED,
        total_nuggets=24,
    )
    assert report.pass_rate == pytest.approx(0.75)
    assert report.avg_nuggets_per_card == pytest.approx(4.0)
    assert report.cost_per_card_usd == pytest.approx(0.02)

    empty = CardBuildReport(
        job_id="job_0",
        total_targets=0,
        processed_targets=0,
        skipped_resumed=0,
        cards_created=0,
        cards_verified=0,
        cards_merged=0,
        cards_dropped=0,
        items_skipped_weak=0,
        failed_items=0,
        total_cost_usd=0.0,
        budget_exceeded=False,
        status=BuildJobStatus.COMPLETED,
    )
    assert empty.pass_rate == 0.0
    assert empty.avg_nuggets_per_card == 0.0
    assert empty.cost_per_card_usd == 0.0


def test_cli_build_cards_dry_run_with_pilot30_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("APP_ENV", "dev")
    pilot_path = REPO_ROOT / "eval" / "configs" / "pilot30.yaml"

    rc = cli.main(["build-cards", "--config", str(pilot_path), "--dry-run"])
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["skills_count"] == 30
    assert payload["skills"][0] == "javascript"
    assert payload["l2_model_id"] == "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert payload["l3_model_id"] == "openai.gpt-oss-120b-1:0"
    assert payload["verifier_model_id"] == "openai.gpt-oss-120b-1:0"
    assert payload["rerank_model_id"] == "amazon.rerank-v1:0"
    assert payload["aws_region"] == "ap-southeast-2"
    assert payload["tier"] == 1
    assert payload["split"] == "all"


def test_cli_build_cards_b_ranking_tsv_reads_tech_column(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("APP_ENV", "dev")
    tsv = tmp_path / "b_ranking.tsv"
    tsv.write_text(
        "rank\ttech\tcategory\tscore\n"
        "1\tjavascript\tlanguage\t0.41\n"
        "2\tgit\tdevops\t0.34\n"
        "3\tsql\tlanguage\t0.30\n",
        encoding="utf-8",
    )

    rc = cli.main(["build-cards", "--b-ranking-tsv", str(tsv), "--top-n", "2", "--dry-run"])
    assert rc == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["skills"] == ["javascript", "git"]
