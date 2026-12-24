"""Composition root for AI-service gRPC server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from datetime import UTC, datetime
from typing import Any

from psycopg_pool import AsyncConnectionPool

from ai_service.api.grpc.admin_servicer import AdminServiceServicer
from ai_service.api.grpc.knowledge_servicer import KnowledgeServiceServicer
from ai_service.api.grpc.server import build_grpc_server, mark_not_serving, mark_serving
from ai_service.api.grpc.session_servicer import SessionServiceServicer
from ai_service.application.admin.service import AdminService
from ai_service.application.card_build.nodes import CardBuildDeps
from ai_service.application.card_build.runner import CardBuildRunner
from ai_service.application.card_build.state import CardBuildConfig
from ai_service.application.knowledge.service import KnowledgeService
from ai_service.application.knowledge.skill_mapper import SkillMapper
from ai_service.application.session.service import SessionApplicationService
from ai_service.domain.models import BuildJob, BuildJobStatus, BuildJobType
from ai_service.domain.policy import PolicyConfig
from ai_service.domain.ports import (
    Embedder,
    GuardClient,
    LLMClient,
    Reranker,
    VerifierClient,
)
from ai_service.infrastructure.auth import (
    AuthServerInterceptor,
    IdentityJwksProvider,
    JwtVerifier,
)
from ai_service.infrastructure.bedrock.claude import BedrockClaudeClient
from ai_service.infrastructure.bedrock.guardrail import BedrockGuardrailClient
from ai_service.infrastructure.bedrock.verifier import BedrockVerifierClient
from ai_service.infrastructure.chunking.chunker import MarkdownDocumentChunker
from ai_service.infrastructure.config import Settings
from ai_service.infrastructure.cost.tracker import CostTracker
from ai_service.infrastructure.cpu_priority import CpuPriorityGate
from ai_service.infrastructure.embedding.qwen3_embedder import (
    FakeEmbedder as FakeQueryEmbedder,
)
from ai_service.infrastructure.embedding.qwen3_embedder import (
    Qwen3CpuEmbedder,
)
from ai_service.infrastructure.fakes.models import (
    FakeGuardClient,
    FakeLLMClient,
    FakeVerifierClient,
)
from ai_service.infrastructure.jobs.runner import InProcessJobRunner
from ai_service.infrastructure.logging import configure_logging
from ai_service.infrastructure.postgres.card_bank import PostgresCardBank
from ai_service.infrastructure.postgres.job_repo import PostgresJobRepository
from ai_service.infrastructure.postgres.kb_repo import PostgresKbRepository
from ai_service.infrastructure.postgres.migrations import run_migrations
from ai_service.infrastructure.postgres.trace_repo import PostgresTraceRepository
from ai_service.infrastructure.rerank import LocalCrossEncoderReranker, build_reranker
from ai_service.infrastructure.retrieval.hybrid_retriever import HybridRetriever
from ai_service.infrastructure.telemetry import OTelServerInterceptor, configure_telemetry

logger = logging.getLogger(__name__)


async def _check_db_ready(pool: AsyncConnectionPool[Any]) -> None:
    """Verify PostgreSQL connectivity before advertising SERVING."""
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT 1")
        row = await cur.fetchone()
        if row is None or row[0] != 1:
            raise RuntimeError("Database readiness check failed")


async def _load_running_jobs(pool: AsyncConnectionPool[Any]) -> list[BuildJob]:
    """Load any jobs left in RUNNING or QUEUED state from a previous process lifecycle."""
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT job_id, job_type, status, total_items, processed_items,
                   failed_items, cards_created, cards_verified,
                   estimated_cost_usd, error_message, started_at, finished_at
            FROM build_jobs
            WHERE status IN (%s, %s)
            ORDER BY started_at ASC NULLS LAST
            """,
            (BuildJobStatus.RUNNING.value, BuildJobStatus.QUEUED.value),
        )
        rows = await cur.fetchall()
    return [
        BuildJob(
            job_id=row[0],
            job_type=BuildJobType(row[1]),
            status=BuildJobStatus(row[2]),
            total_items=int(row[3]),
            processed_items=int(row[4]),
            failed_items=int(row[5]),
            cards_created=int(row[6]),
            cards_verified=int(row[7]),
            estimated_cost_usd=float(row[8]),
            error_message=row[9] or "",
            started_at=row[10],
            finished_at=row[11],
        )
        for row in rows
    ]


async def serve(settings: Settings | None = None) -> None:
    cfg = settings or Settings()  # type: ignore[call-arg]
    configure_logging(cfg.log_level)
    tracer = configure_telemetry(cfg.otel_service_name, cfg.otel_exporter_otlp_endpoint)

    if cfg.migrations_dir.is_dir():
        try:
            applied = await run_migrations(cfg.database_url, cfg.migrations_dir)
            logger.info("migrations_checked", extra={"applied_count": len(applied)})
        except Exception:
            logger.exception("migrations_failed")
            raise

    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=cfg.database_url,
        min_size=1,
        max_size=10,
        open=False,
    )
    await pool.open()

    try:
        kb_repo = PostgresKbRepository(pool)
        card_bank = PostgresCardBank(cfg.database_url)
        job_repo = PostgresJobRepository(cfg.database_url)
        trace_repo = PostgresTraceRepository(cfg.database_url)
        cost_tracker = CostTracker(
            daily_budget_usd=cfg.llm_daily_budget_usd,
            trace_repo=trace_repo,
        )

        cpu_gate = CpuPriorityGate()

        embedder: Qwen3CpuEmbedder | FakeQueryEmbedder
        if cfg.embed_fake:
            embedder = FakeQueryEmbedder(dim=cfg.embed_dim)
        else:
            embedder = Qwen3CpuEmbedder(
                cfg.embed_model_path,
                dim=cfg.embed_dim,
                bulk_batch_size=cfg.embed_bulk_batch_size,
                priority_gate=cpu_gate,
            )

        retriever = HybridRetriever(pool=pool, embedder=embedder)

        reranker: Reranker = build_reranker(
            cfg,
            cost_tracker=cost_tracker,
            priority_gate=cpu_gate,
        )

        llm_client: LLMClient
        if cfg.llm_fake:
            llm_client = FakeLLMClient()
        else:
            llm_client = BedrockClaudeClient(
                region_name=cfg.aws_region,
                l1_model_id=cfg.l1_model_id,
                l2_model_id=cfg.l2_model_id,
                cost_tracker=cost_tracker,
            )

        verifier: VerifierClient
        if cfg.verifier_fake:
            verifier = FakeVerifierClient()
        else:
            verifier = BedrockVerifierClient(
                region_name=cfg.aws_region,
                model_id=cfg.l3_model_id,
                cost_tracker=cost_tracker,
            )

        guard_client: GuardClient
        if cfg.guard_fake:
            guard_client = FakeGuardClient()
        else:
            guard_client = BedrockGuardrailClient(
                region_name=cfg.aws_region,
                guardrail_id=cfg.bedrock_guardrail_id,
                guardrail_version=cfg.bedrock_guardrail_version,
                cost_tracker=cost_tracker,
            )

        skill_mapper = (
            SkillMapper.from_yaml(cfg.skills_taxonomy_path)
            if cfg.skills_taxonomy_path.is_file()
            else SkillMapper(set())
        )
        chunker = MarkdownDocumentChunker()
        job_runner = InProcessJobRunner(job_repo=job_repo)
        embedder_port: Embedder = embedder
        card_build_deps = CardBuildDeps(
            retriever=retriever,
            reranker=reranker,
            llm=llm_client,
            verifier=verifier,
            embedder=embedder_port,
            card_bank=card_bank,
            config=CardBuildConfig(
                l2_model_id=cfg.l2_model_id,
            ),
        )
        card_build_runner = CardBuildRunner(deps=card_build_deps, job_repo=job_repo)

        knowledge_service = KnowledgeService(embedder=embedder_port, kb_repo=kb_repo)
        session_service = SessionApplicationService(
            card_picker=card_bank,
            card_bank=card_bank,
            embedder=embedder_port,
            retriever=retriever,
            reranker=reranker,
            llm_client=llm_client,
            guard_client=guard_client,
            l1_model_id=cfg.l1_model_id,
            trace_repo=trace_repo,
            report_chunk_resolver=kb_repo.get_chunks_by_ids,
            policy_config=PolicyConfig(),
            tau_off=cfg.policy_tau_off,
            retrieve_top_k=cfg.retrieval_top_k,
            retrieval_mode=cfg.retrieval_mode,
            agent_max_tool_calls=cfg.agent_max_tool_calls,
            agent_timeout_seconds=cfg.agent_timeout_seconds,
        )
        admin_service = AdminService(
            kb_repo=kb_repo,
            card_bank=card_bank,
            job_repo=job_repo,
            embedder=embedder_port,
            chunker=chunker,
            skill_mapper=skill_mapper,
            job_dispatcher=job_runner,
            card_build_executor=card_build_runner,
        )

        jwks_provider = IdentityJwksProvider(cfg.identity_grpc_addr)
        jwt_verifier = JwtVerifier(
            jwks_provider,
            expected_issuer=cfg.jwt_expected_issuer,
            expected_audience=cfg.jwt_expected_audience,
        )

        interceptors = [
            OTelServerInterceptor(tracer=tracer),
            AuthServerInterceptor(verifier=jwt_verifier),
        ]

        server, bound_port = build_grpc_server(
            session_servicer=SessionServiceServicer(session_service),
            knowledge_servicer=KnowledgeServiceServicer(knowledge_service),
            admin_servicer=AdminServiceServicer(admin_service),
            port=cfg.grpc_port,
            interceptors=interceptors,
            enable_reflection=cfg.is_dev,
        )

        await mark_not_serving(server)
        await server.start()

        # Readiness checks: DB connectivity + local model load & warmup
        await _check_db_ready(pool)
        if isinstance(embedder, Qwen3CpuEmbedder):
            logger.info(
                "warming_up_embed_model",
                extra={"model_path": str(cfg.embed_model_path), "dim": cfg.embed_dim},
            )
            await asyncio.to_thread(embedder.warmup)
        if isinstance(reranker, LocalCrossEncoderReranker):
            logger.info(
                "warming_up_rerank_model",
                extra={
                    "model_path": cfg.rerank_model_path,
                    "max_length": cfg.rerank_max_length,
                    "dtype": cfg.rerank_dtype,
                },
            )
            await asyncio.to_thread(reranker.warmup)

        async def _resume_job(job: BuildJob) -> None:
            if job.job_type == BuildJobType.CARD_BANK:
                await admin_service.build_card_bank(resume_job_id=job.job_id)
            else:
                await job_repo.update_job(
                    BuildJob(
                        job_id=job.job_id,
                        job_type=job.job_type,
                        status=BuildJobStatus.FAILED,
                        total_items=job.total_items,
                        processed_items=job.processed_items,
                        failed_items=job.failed_items + 1,
                        cards_created=job.cards_created,
                        cards_verified=job.cards_verified,
                        estimated_cost_usd=job.estimated_cost_usd,
                        error_message="Interrupted by server restart",
                        started_at=job.started_at,
                        finished_at=datetime.now(UTC),
                    )
                )

        running_jobs = await _load_running_jobs(pool)
        resumed = await job_runner.resume_running_jobs(running_jobs, _resume_job)
        if resumed:
            logger.info("resumed_running_jobs", extra={"job_ids": resumed})

        await mark_serving(server)
        logger.info(
            "ai_service_started",
            extra={
                "port": bound_port,
                "app_env": cfg.app_env,
                "reflection_enabled": cfg.is_dev,
            },
        )

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)

        await stop_event.wait()
        logger.info("ai_service_stopping")
        await mark_not_serving(server)
        await server.stop(grace=5.0)
        await job_runner.drain()
    finally:
        await pool.close()


def main() -> None:
    asyncio.run(serve())


if __name__ == "__main__":
    main()
