"""CLI commands for AI-service KB loading and embedding parity verification."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from ai_service.infrastructure.config import Settings
from ai_service.infrastructure.embedding.parity import verify_kaggle_parity
from ai_service.infrastructure.postgres.kb_loader import load_kb_to_postgres

# Offline card build is not latency-bound, but new accounts get low, non-adjustable
# Bedrock RPM (gpt-oss-120b 100, Haiku 10). Back off longer on throttling instead of failing items.
OFFLINE_BEDROCK_MAX_ATTEMPTS = 8
OFFLINE_BEDROCK_MAX_DELAY_SECONDS = 30.0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-service-cli",
        description="AI-service operational CLI (KB loader, embedding parity check).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    load_cmd = sub.add_parser("load-kb", help="Load KB parquet + .npy into ParadeDB via COPY.")
    load_cmd.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../docs/chunk/output"),
        help="Directory containing chunks.parquet, parents.parquet, emb_qwen3_0.6b_d512.npy",
    )
    load_cmd.add_argument(
        "--sources-tsv",
        type=Path,
        default=Path("../docs/data/SOURCES.tsv"),
        help="Path to docs/data/SOURCES.tsv for license/attribution metadata",
    )
    load_cmd.add_argument(
        "--taxonomy",
        type=Path,
        default=None,
        help="Path to taxonomy/skills.yaml (defaults to SKILLS_TAXONOMY_PATH)",
    )
    load_cmd.add_argument(
        "--database-url",
        type=str,
        default=None,
        help="PostgreSQL connection URL (defaults to DATABASE_URL)",
    )
    load_cmd.add_argument(
        "--batch-size",
        type=int,
        default=5000,
        help="Rows per COPY batch (default: 5000)",
    )
    load_cmd.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip manifest.json SHA-256 verification",
    )
    load_cmd.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max rows to load (for local smoke testing)",
    )

    parity_cmd = sub.add_parser(
        "verify-embed-parity",
        help="Re-embed N random chunks on CPU and verify cosine >= 0.99 vs Kaggle .npy",
    )
    parity_cmd.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../docs/chunk/output"),
    )
    parity_cmd.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to Qwen3-Embedding-0.6B (defaults to EMBED_MODEL_PATH)",
    )
    parity_cmd.add_argument("--sample-size", type=int, default=200)
    parity_cmd.add_argument("--cosine-threshold", type=float, default=0.99)
    parity_cmd.add_argument("--output-dir", type=Path, default=Path("eval/runs"))
    parity_cmd.add_argument("--run-id", type=str, default=None)

    build_cmd = sub.add_parser(
        "build-cards",
        help="Run Corrective RAG card-bank build workflow (resumable, budget-capped).",
    )
    build_cmd.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config (e.g. eval/configs/pilot30.yaml) with skills & limits.",
    )
    build_cmd.add_argument(
        "--skills",
        type=str,
        default="",
        help="Comma-separated skill IDs (e.g. 'python,sql'). Overrides --config/--b-ranking-tsv.",
    )
    build_cmd.add_argument(
        "--b-ranking-tsv",
        type=Path,
        default=Path("../docs/data/taxonomy/b_ranking.tsv"),
        help="Path to b_ranking.tsv for pilot top-N tier B skills.",
    )
    build_cmd.add_argument("--top-n", type=int, default=30)
    build_cmd.add_argument("--job-id", type=str, default=None)
    build_cmd.add_argument("--run-id", type=str, default=None)
    build_cmd.add_argument("--cards-per-skill", type=int, default=None)
    build_cmd.add_argument("--max-budget-usd", type=float, default=None)
    build_cmd.add_argument("--split", type=str, default=None)
    build_cmd.add_argument("--tier", type=int, default=None)
    build_cmd.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Max concurrent targets to process in build-cards (default: 1).",
    )
    build_cmd.add_argument(
        "--until-complete",
        type=int,
        default=1,
        help=(
            "Run up to N build-cards passes, stopping early when all skills "
            "are complete or a pass stores 0 cards (default: 1)."
        ),
    )
    build_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved skill list and config without invoking paid Bedrock APIs.",
    )
    build_cmd.add_argument(
        "--confirm-cost",
        action="store_true",
        help="Explicitly confirm paid Bedrock API usage for live card-bank builds.",
    )
    build_cmd.add_argument("--output-dir", type=Path, default=Path("eval/runs"))

    eval_cmd = sub.add_parser(
        "eval",
        help="Run config-driven ablation suites (A1-A16) or aggregate run reports.",
    )
    eval_cmd.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to an ablation YAML config (e.g. eval/configs/a1_retrieval_hybrid.yaml).",
    )
    eval_cmd.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to JSONL dataset file for running the ablation config.",
    )
    eval_cmd.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("eval/runs"),
        help="Directory where immutable run folders are stored (default: eval/runs).",
    )
    eval_cmd.add_argument(
        "--aggregate",
        action="store_true",
        help="Aggregate completed runs in --runs-dir into a Markdown or CSV report.",
    )
    eval_cmd.add_argument(
        "--format",
        choices=("markdown", "csv"),
        default="markdown",
        help="Output format for --aggregate (default: markdown).",
    )
    eval_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve and print config + deterministic run_id without executing.",
    )

    return parser


async def run_build_cards_passes(
    *,
    runner: Any,
    card_bank: Any,
    job_repo: Any,
    skill_chunks: dict[str, list[Any]],
    skills: list[str],
    cards_per_skill: int,
    target_tier: int,
    target_split: str | None,
    job_id: str | None = None,
    max_budget_usd: float = 1.0,
    predictions_path: Path | None = None,
    concurrency: int = 1,
    until_complete: int = 1,
) -> dict[str, object]:
    """Run up to `until_complete` build-cards passes, excluding previously attempted targets."""
    from ai_service.application.card_build.nodes import plan_targets
    from ai_service.application.card_build.runner import parse_target_key
    from ai_service.domain.models import CardKind

    max_passes = max(1, until_complete)
    passes: list[dict[str, object]] = []
    reports: list[Any] = []
    remaining_budget = max_budget_usd
    stop_reason = "max_passes_reached"

    for pass_num in range(1, max_passes + 1):
        existing_counts: dict[str, int] = {}
        for skill_id in skills:
            _, count = await card_bank.list_cards(
                skill_id=skill_id,
                kind=CardKind.MAIN,
                include_rejected=False,
                limit=1,
                offset=0,
            )
            existing_counts[skill_id] = count

        if all(existing_counts.get(s, 0) >= cards_per_skill for s in skills):
            stop_reason = "all_skills_complete"
            break

        raw_keys = await job_repo.list_all_target_keys()
        exclude_targets: set[tuple[str, str]] = set()
        for key in raw_keys:
            parsed = parse_target_key(key)
            if parsed is not None:
                exclude_targets.add(parsed)

        targets = plan_targets(
            skill_chunks=skill_chunks,
            existing_counts=existing_counts,
            cards_per_skill=cards_per_skill,
            target_tier=target_tier,
            target_split=target_split,
            exclude_targets=exclude_targets,
        )
        if not targets:
            stop_reason = "no_remaining_targets"
            break

        pass_job_id = (
            job_id if (job_id is None or pass_num == 1) else f"{job_id}_p{pass_num}"
        )
        report = await runner.run(
            targets=targets,
            job_id=pass_job_id,
            max_budget_usd=remaining_budget,
            cards_per_skill=cards_per_skill,
            predictions_path=predictions_path,
            concurrency=concurrency,
        )
        reports.append(report)
        remaining_budget = max(0.0, remaining_budget - report.total_cost_usd)

        pass_summary: dict[str, object] = asdict(report)
        pass_summary["pass"] = pass_num
        pass_summary["status"] = report.status.value
        pass_summary["pass_rate"] = round(report.pass_rate, 4)
        pass_summary["avg_nuggets_per_card"] = round(report.avg_nuggets_per_card, 4)
        pass_summary["cost_per_card_usd"] = round(report.cost_per_card_usd, 6)
        passes.append(pass_summary)

        if report.budget_exceeded:
            stop_reason = "budget_exceeded"
            break
        if report.cards_created == 0:
            stop_reason = "no_progress"
            break

    if not passes:
        return {
            "job_id": job_id,
            "total_targets": 0,
            "processed_targets": 0,
            "skipped_resumed": 0,
            "cards_created": 0,
            "cards_verified": 0,
            "cards_merged": 0,
            "cards_dropped": 0,
            "items_skipped_weak": 0,
            "failed_items": 0,
            "total_nuggets": 0,
            "total_cost_usd": 0.0,
            "budget_exceeded": False,
            "status": "completed",
            "pass_rate": 0.0,
            "avg_nuggets_per_card": 0.0,
            "cost_per_card_usd": 0.0,
            "passes_run": 0,
            "stop_reason": stop_reason,
            "passes": passes,
        }

    last_report = reports[-1]
    total_targets = sum(int(r.total_targets) for r in reports)
    processed_targets = sum(int(r.processed_targets) for r in reports)
    skipped_resumed = sum(int(r.skipped_resumed) for r in reports)
    cards_created = sum(int(r.cards_created) for r in reports)
    cards_verified = sum(int(r.cards_verified) for r in reports)
    cards_merged = sum(int(r.cards_merged) for r in reports)
    cards_dropped = sum(int(r.cards_dropped) for r in reports)
    items_skipped_weak = sum(int(r.items_skipped_weak) for r in reports)
    failed_items = sum(int(r.failed_items) for r in reports)
    total_nuggets = sum(int(r.total_nuggets) for r in reports)
    total_cost_usd = sum(float(r.total_cost_usd) for r in reports)
    budget_exceeded = any(bool(r.budget_exceeded) for r in reports)

    pass_rate = cards_verified / processed_targets if processed_targets > 0 else 0.0
    avg_nuggets = total_nuggets / cards_created if cards_created > 0 else 0.0
    cost_per_card = total_cost_usd / cards_created if cards_created > 0 else 0.0

    return {
        "job_id": last_report.job_id,
        "total_targets": total_targets,
        "processed_targets": processed_targets,
        "skipped_resumed": skipped_resumed,
        "cards_created": cards_created,
        "cards_verified": cards_verified,
        "cards_merged": cards_merged,
        "cards_dropped": cards_dropped,
        "items_skipped_weak": items_skipped_weak,
        "failed_items": failed_items,
        "total_nuggets": total_nuggets,
        "total_cost_usd": total_cost_usd,
        "budget_exceeded": budget_exceeded,
        "status": last_report.status.value,
        "pass_rate": round(pass_rate, 4),
        "avg_nuggets_per_card": round(avg_nuggets, 4),
        "cost_per_card_usd": round(cost_per_card, 6),
        "passes_run": len(passes),
        "stop_reason": stop_reason,
        "passes": passes,
    }


async def _run_build_cards_live(
    *,
    settings: Settings,
    skills: list[str],
    job_id: str | None,
    cards_per_skill: int,
    max_budget_usd: float,
    target_tier: int,
    target_split: str | None,
    predictions_path: Path | None = None,
    concurrency: int = 1,
    until_complete: int = 1,
) -> dict[str, object]:
    """Build real dependencies from Settings and execute CardBuildRunner."""
    from psycopg_pool import AsyncConnectionPool

    from ai_service.application.card_build.nodes import CardBuildDeps
    from ai_service.application.card_build.runner import CardBuildRunner
    from ai_service.application.card_build.state import CardBuildConfig
    from ai_service.domain.ports import Embedder, LLMClient, Reranker, VerifierClient
    from ai_service.infrastructure.bedrock.claude import BedrockClaudeClient
    from ai_service.infrastructure.bedrock.verifier import BedrockVerifierClient
    from ai_service.infrastructure.cost.tracker import CostTracker
    from ai_service.infrastructure.embedding.qwen3_embedder import (
        FakeEmbedder as FakeQueryEmbedder,
    )
    from ai_service.infrastructure.embedding.qwen3_embedder import Qwen3CpuEmbedder
    from ai_service.infrastructure.fakes.models import (
        FakeLLMClient,
        FakeVerifierClient,
    )
    from ai_service.infrastructure.postgres.card_bank import PostgresCardBank
    from ai_service.infrastructure.postgres.job_repo import PostgresJobRepository
    from ai_service.infrastructure.postgres.kb_repo import PostgresKbRepository
    from ai_service.infrastructure.postgres.trace_repo import PostgresTraceRepository
    from ai_service.infrastructure.rerank import build_reranker
    from ai_service.infrastructure.retrieval.hybrid_retriever import HybridRetriever

    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=4,
        open=False,
    )
    await pool.open()
    try:
        kb_repo = PostgresKbRepository(pool)
        card_bank = PostgresCardBank(settings.database_url)
        job_repo = PostgresJobRepository(settings.database_url)
        trace_repo = PostgresTraceRepository(settings.database_url)
        cost_tracker = CostTracker(
            daily_budget_usd=settings.llm_daily_budget_usd,
            trace_repo=trace_repo,
        )

        embedder: Qwen3CpuEmbedder | FakeQueryEmbedder
        if settings.embed_fake:
            embedder = FakeQueryEmbedder(dim=settings.embed_dim)
        else:
            embedder = Qwen3CpuEmbedder(settings.embed_model_path, dim=settings.embed_dim)
            await asyncio.to_thread(embedder.load)

        embedder_port: Embedder = embedder
        retriever = HybridRetriever(pool=pool, embedder=embedder)

        reranker: Reranker = build_reranker(settings, cost_tracker=cost_tracker)

        llm_client: LLMClient
        if settings.llm_fake:
            llm_client = FakeLLMClient()
        else:
            llm_client = BedrockClaudeClient(
                region_name=settings.aws_region,
                l1_model_id=settings.l1_model_id,
                l2_model_id=settings.l2_model_id,
                cost_tracker=cost_tracker,
                max_attempts=OFFLINE_BEDROCK_MAX_ATTEMPTS,
                max_delay_seconds=OFFLINE_BEDROCK_MAX_DELAY_SECONDS,
            )

        verifier: VerifierClient
        if settings.verifier_fake:
            verifier = FakeVerifierClient()
        else:
            verifier = BedrockVerifierClient(
                region_name=settings.aws_region,
                model_id=settings.verifier_model_id,
                cost_tracker=cost_tracker,
                max_attempts=OFFLINE_BEDROCK_MAX_ATTEMPTS,
                max_delay_seconds=OFFLINE_BEDROCK_MAX_DELAY_SECONDS,
            )

        deps = CardBuildDeps(
            retriever=retriever,
            reranker=reranker,
            llm=llm_client,
            verifier=verifier,
            embedder=embedder_port,
            card_bank=card_bank,
            config=CardBuildConfig(
                l2_model_id=settings.l2_model_id,
                cards_per_skill=cards_per_skill,
                max_budget_usd=max_budget_usd,
                target_tier=target_tier,
                target_split=target_split,
            ),
        )
        runner = CardBuildRunner(deps=deps, job_repo=job_repo)

        skill_chunks = await kb_repo.get_skill_chunks(
            skills,
            limit_per_skill=max(100, cards_per_skill * 20),
        )
        return await run_build_cards_passes(
            runner=runner,
            card_bank=card_bank,
            job_repo=job_repo,
            skill_chunks=skill_chunks,
            skills=skills,
            cards_per_skill=cards_per_skill,
            target_tier=target_tier,
            target_split=target_split,
            job_id=job_id,
            max_budget_usd=max_budget_usd,
            predictions_path=predictions_path,
            concurrency=concurrency,
            until_complete=until_complete,
        )
    finally:
        await pool.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = Settings()  # type: ignore[call-arg]

    if args.command == "load-kb":
        stats = load_kb_to_postgres(
            database_url=args.database_url or settings.database_url,
            data_dir=args.data_dir,
            taxonomy_path=args.taxonomy or settings.skills_taxonomy_path,
            sources_tsv=args.sources_tsv,
            batch_size=args.batch_size,
            verify_checksum=not args.skip_checksum,
            limit=args.limit,
        )
        summary = {
            "documents_loaded": stats.documents_loaded,
            "parents_loaded": stats.parents_loaded,
            "chunks_loaded": stats.chunks_loaded,
            "elapsed_seconds": round(stats.elapsed_seconds, 2),
            "unmatched_tier_b": stats.skill_report.unmatched_tier_b,
            "unmatched_other_count": len(stats.skill_report.unmatched_other),
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "verify-embed-parity":
        report = asyncio.run(
            verify_kaggle_parity(
                data_dir=args.data_dir,
                model_path=args.model_path or settings.embed_model_path,
                sample_size=args.sample_size,
                cosine_threshold=args.cosine_threshold,
                output_dir=args.output_dir,
                run_id=args.run_id,
            )
        )
        print(json.dumps(asdict(report), indent=2))
        return 0 if report.passed_cosine_threshold else 1

    if args.command == "build-cards":
        cfg_data: dict[str, Any] = {}
        if args.config is not None:
            raw_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                cfg_data = raw_cfg

        cards_per_skill = (
            args.cards_per_skill
            if args.cards_per_skill is not None
            else int(cfg_data.get("cards_per_skill", 5))
        )
        max_budget_usd = (
            args.max_budget_usd
            if args.max_budget_usd is not None
            else float(cfg_data.get("max_budget_usd", 1.0))
        )
        raw_split = args.split if args.split is not None else cfg_data.get("split")
        split: str | None = str(raw_split) if raw_split not in (None, "") else None
        tier = args.tier if args.tier is not None else int(cfg_data.get("tier", 1))

        skills = [s.strip() for s in args.skills.split(",") if s.strip()]
        if not skills and isinstance(cfg_data.get("skills"), list):
            skills = [str(s).strip() for s in cfg_data["skills"] if str(s).strip()]
        if not skills and args.b_ranking_tsv.exists():
            with args.b_ranking_tsv.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh, delimiter="\t")
                for row in reader:
                    tech = (row.get("tech") or "").strip()
                    if tech:
                        skills.append(tech)
                    if len(skills) >= args.top_n:
                        break
        summary = {
            "command": "build-cards",
            "dry_run": bool(args.dry_run),
            "config": str(args.config) if args.config is not None else None,
            "job_id": args.job_id,
            "skills_count": len(skills),
            "skills": skills,
            "cards_per_skill": cards_per_skill,
            "max_budget_usd": max_budget_usd,
            "tier": tier,
            "split": split,
            "until_complete": max(1, args.until_complete),
            "l2_model_id": settings.l2_model_id,
            "l3_model_id": settings.l3_model_id,
            "verifier_model_id": getattr(settings, "verifier_model_id", settings.l3_model_id),
            "rerank_model_id": getattr(settings, "rerank_model_id", ""),
            "aws_region": getattr(settings, "aws_region", ""),
        }
        if args.dry_run:
            print(json.dumps(summary, indent=2))
            return 0
        is_fake_mode = (
            settings.llm_fake
            and settings.verifier_fake
            and settings.effective_rerank_provider == "fake"
        )
        if not args.confirm_cost and not is_fake_mode:
            print(
                json.dumps(
                    {
                        **summary,
                        "status": "blocked_confirm_cost",
                        "message": (
                            "Live build-cards invokes paid Bedrock APIs. "
                            "Re-run with --confirm-cost (or --dry-run / fake mode)."
                        ),
                    },
                    indent=2,
                )
            )
            return 1
        from eval.harness.run_store import RunStore

        run_ctx = RunStore(args.output_dir).create_run(
            config=summary,
            run_id=args.run_id,
            prefix="card_build",
        )
        report_payload = asyncio.run(
            _run_build_cards_live(
                settings=settings,
                skills=skills,
                job_id=args.job_id,
                cards_per_skill=cards_per_skill,
                max_budget_usd=max_budget_usd,
                target_tier=tier,
                target_split=split,
                predictions_path=run_ctx.predictions_path,
                concurrency=max(1, args.concurrency),
                until_complete=max(1, args.until_complete),
            )
        )
        run_ctx.write_metrics(report_payload)
        output = {
            **summary,
            **report_payload,
            "run_id": run_ctx.run_id,
            "run_dir": str(run_ctx.run_dir),
        }
        print(json.dumps(output, indent=2))
        return 0 if report_payload.get("status") == "completed" else 1

    if args.command == "eval":
        from eval.harness.report import (
            aggregate_runs,
            discover_run_dirs,
            render_csv,
            render_markdown_table,
        )
        from eval.harness.run_store import make_run_id
        from eval.harness.runners import load_eval_config, run_ablation

        if args.aggregate:
            run_dirs = discover_run_dirs(args.runs_dir)
            keys, rows = aggregate_runs(run_dirs)
            if args.format == "csv":
                print(render_csv(rows, keys), end="")
            else:
                print(render_markdown_table(rows, keys), end="")
            return 0

        if args.config is None:
            parser.error("eval requires either --config <path> or --aggregate")

        cfg = load_eval_config(args.config)
        planned_id = make_run_id(cfg.to_dict(), prefix=cfg.ablation_id.lower())
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "command": "eval",
                        "dry_run": True,
                        "planned_run_id": planned_id,
                        "config": cfg.to_dict(),
                    },
                    indent=2,
                )
            )
            return 0

        records: list[dict[str, object]] = []
        if args.dataset is not None:
            for line in args.dataset.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))

        res = run_ablation(cfg, records, runs_dir=args.runs_dir)
        print(
            json.dumps(
                {
                    "run_id": res.run_id,
                    "run_dir": str(res.run_dir),
                    "metrics": res.metrics,
                    "predictions_count": res.predictions_count,
                    "total_cost_usd": res.total_cost_usd,
                },
                indent=2,
            )
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
