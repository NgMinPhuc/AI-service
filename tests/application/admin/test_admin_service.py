"""Unit tests for AdminService and InProcessJobRunner (Plan 007)."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime

import pytest

from ai_service.application.admin import (
    AdminService,
    AdminServiceConfig,
    DocumentPayload,
    validate_license,
)
from ai_service.application.card_build.runner import CardBuildReport
from ai_service.application.knowledge.skill_mapper import SkillMapper
from ai_service.domain.errors import ConflictError, NotFoundError, ValidationError
from ai_service.domain.models import (
    BuildJob,
    BuildJobStatus,
    BuildJobType,
    Card,
    CardKind,
    Chunk,
    Nugget,
    NuggetImportance,
)
from ai_service.infrastructure.chunking import MarkdownDocumentChunker
from ai_service.infrastructure.fakes.models import FakeEmbedder
from ai_service.infrastructure.fakes.repositories import (
    FakeCardBank,
    FakeJobRepository,
    FakeKbRepository,
)
from ai_service.infrastructure.jobs import InProcessJobRunner


class _SlowCardBuildExecutor:
    """Fake CardBuildExecutor with controllable gate for concurrency/resume tests."""

    def __init__(self, job_repo: FakeJobRepository, *, gate: asyncio.Event | None = None) -> None:
        self._job_repo = job_repo
        self._gate = gate
        self.calls: list[tuple[str | None, list[tuple[str, str]], int | None]] = []

    async def run(
        self,
        *,
        targets: list[tuple[str, str]],
        job_id: str | None = None,
        max_budget_usd: float | None = None,
        cards_per_skill: int | None = None,
    ) -> CardBuildReport:
        _ = max_budget_usd
        self.calls.append((job_id, list(targets), cards_per_skill))
        resolved_id = job_id or "job_fake"
        await self._job_repo.update_job(
            BuildJob(
                job_id=resolved_id,
                job_type=BuildJobType.CARD_BANK,
                status=BuildJobStatus.RUNNING,
                total_items=len(targets),
                started_at=datetime.now(UTC),
            )
        )
        if self._gate is not None:
            await self._gate.wait()
        await self._job_repo.update_job(
            BuildJob(
                job_id=resolved_id,
                job_type=BuildJobType.CARD_BANK,
                status=BuildJobStatus.COMPLETED,
                total_items=len(targets),
                processed_items=len(targets),
                cards_created=len(targets),
                cards_verified=len(targets),
                estimated_cost_usd=0.05,
                started_at=datetime.now(UTC),
                finished_at=datetime.now(UTC),
            )
        )
        return CardBuildReport(
            job_id=resolved_id,
            total_targets=len(targets),
            processed_targets=len(targets),
            skipped_resumed=0,
            cards_created=len(targets),
            cards_verified=len(targets),
            cards_merged=0,
            cards_dropped=0,
            items_skipped_weak=0,
            failed_items=0,
            total_cost_usd=0.05,
            budget_exceeded=False,
            status=BuildJobStatus.COMPLETED,
        )


def _make_skill_mapper() -> SkillMapper:
    return SkillMapper(
        canonical_ids={"postgresql", "python", "redis"},
        alias_to_id={"postgres": "postgresql", "pg": "postgresql", "py": "python"},
    )


@pytest.mark.parametrize(
    "bad_license",
    [
        "",
        "   ",
        "CC-BY-NC-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-NC-SA-4.0",
        "Proprietary",
        "All Rights Reserved",
        "UNKNOWN",
        "SomeCustomLicense-1.0",
    ],
)
def test_validate_license_blocks_disallowed(bad_license: str) -> None:
    with pytest.raises(ValidationError):
        validate_license(bad_license)


@pytest.mark.parametrize("good_license", ["MIT", "Apache-2.0", "CC-BY-4.0", "CC-BY-SA-4.0"])
def test_validate_license_allows_open(good_license: str) -> None:
    assert validate_license(good_license) == good_license


async def test_ingest_documents_happy_path_and_overwrite() -> None:
    kb_repo = FakeKbRepository()
    card_bank = FakeCardBank()
    job_repo = FakeJobRepository()
    runner = InProcessJobRunner(job_repo=job_repo)
    service = AdminService(
        kb_repo=kb_repo,
        card_bank=card_bank,
        job_repo=job_repo,
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
        job_dispatcher=runner,
    )

    doc = DocumentPayload(
        document_id="doc-1",
        title="Postgres B-Tree Guide",
        content_markdown=(
            "# B-Tree\n\nPostgreSQL B-tree indexes speed up equality and range lookups."
        ),
        source_url="https://example.com/pg",
        license="MIT",
        attribution="Example Authors",
        hint_skill_ids=("pg",),
    )

    res = await service.ingest_documents([doc], overwrite_existing=False)
    assert res.status == BuildJobStatus.QUEUED
    assert res.documents_accepted == 1
    await runner.wait_for_job(res.job_id)

    job = await service.get_build_job(res.job_id)
    assert job.status == BuildJobStatus.COMPLETED
    assert job.processed_items == 1
    assert job.failed_items == 0
    assert "doc-1" in kb_repo._documents
    assert len(kb_repo._chunks) >= 1
    for chunk in kb_repo._chunks.values():
        assert "postgresql" in chunk.skills
        assert chunk.embedding is not None and len(chunk.embedding) == 8

    # Re-ingest without overwrite_existing -> skipped
    res2 = await service.ingest_documents([doc], overwrite_existing=False)
    await runner.wait_for_job(res2.job_id)
    items2 = await job_repo.list_items(res2.job_id)
    assert items2[0].metadata["outcome"] == "skipped_existing"

    # Re-ingest with overwrite_existing=True -> ingested
    res3 = await service.ingest_documents([doc], overwrite_existing=True)
    await runner.wait_for_job(res3.job_id)
    items3 = await job_repo.list_items(res3.job_id)
    assert items3[0].metadata["outcome"] == "ingested"


async def test_named_skills_are_not_mixed_with_guessed_ones() -> None:
    kb_repo = FakeKbRepository()
    service = AdminService(
        kb_repo=kb_repo,
        card_bank=FakeCardBank(),
        job_repo=FakeJobRepository(),
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=SkillMapper({"mysql", "postgresql"}),
    )
    body = "# Indexes\n\nUnlike postgresql, InnoDB stores rows in the primary key."
    await service.ingest_documents(
        [
            DocumentPayload("hinted", "Indexes", body, license="MIT", hint_skill_ids=("mysql",)),
            DocumentPayload("plain", "Indexes", body, license="MIT"),
        ]
    )
    found = {c.document_id: c.skills for c in kb_repo._chunks.values()}
    assert found == {"hinted": ("mysql",), "plain": ("postgresql",)}


async def test_ingest_documents_enforces_limits() -> None:
    service = AdminService(
        kb_repo=FakeKbRepository(),
        card_bank=FakeCardBank(),
        job_repo=FakeJobRepository(),
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
        config=AdminServiceConfig(max_documents_per_request=2, max_document_bytes=100),
    )

    doc = DocumentPayload(
        document_id="d1",
        title="T",
        content_markdown="short body text here",
        license="MIT",
    )
    with pytest.raises(ValidationError, match="Too many documents"):
        await service.ingest_documents([doc, doc, doc])

    big_doc = DocumentPayload(
        document_id="d2",
        title="T",
        content_markdown="x" * 150,
        license="MIT",
    )
    with pytest.raises(ValidationError, match="exceeds max size"):
        await service.ingest_documents([big_doc])


async def test_build_card_bank_max_one_concurrent_and_resume() -> None:
    kb_repo = FakeKbRepository()
    await kb_repo.save_chunks(
        [
            Chunk(
                chunk_id="c-pg-1",
                document_id="doc-pg",
                parent_id=None,
                index_text="PostgreSQL MVCC",
                heading_path="postgresql > mvcc",
                skills=("postgresql",),
            )
        ]
    )
    job_repo = FakeJobRepository()
    runner = InProcessJobRunner(job_repo=job_repo)
    gate = asyncio.Event()
    executor = _SlowCardBuildExecutor(job_repo, gate=gate)

    service = AdminService(
        kb_repo=kb_repo,
        card_bank=FakeCardBank(),
        job_repo=job_repo,
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
        job_dispatcher=runner,
        card_build_executor=executor,
    )

    # First card build starts and blocks on gate
    res = await service.build_card_bank(skill_ids=["postgresql"])
    assert res.status == BuildJobStatus.QUEUED
    assert runner.is_card_build_running()

    # Second concurrent card build is rejected
    with pytest.raises(ConflictError, match="already running"):
        await service.build_card_bank(skill_ids=["python"])

    # Release gate -> job finishes
    gate.set()
    await runner.wait_for_job(res.job_id)
    assert not runner.is_card_build_running()
    job = await service.get_build_job(res.job_id)
    assert job.status == BuildJobStatus.COMPLETED
    assert job.estimated_cost_usd == pytest.approx(0.05)


async def test_job_runner_resumes_running_jobs_after_restart() -> None:
    job_repo = FakeJobRepository()
    stuck_job = BuildJob(
        job_id="cardbuild_stuck",
        job_type=BuildJobType.CARD_BANK,
        status=BuildJobStatus.RUNNING,
        total_items=3,
        processed_items=1,
    )
    await job_repo.create_job(stuck_job)

    resumed_seen: list[str] = []

    async def _resume(job: BuildJob) -> None:
        resumed_seen.append(job.job_id)
        await job_repo.update_job(
            BuildJob(
                job_id=job.job_id,
                job_type=job.job_type,
                status=BuildJobStatus.COMPLETED,
                total_items=job.total_items,
                processed_items=job.total_items,
            )
        )

    runner = InProcessJobRunner(job_repo=job_repo)
    resumed_ids = await runner.resume_running_jobs([stuck_job], _resume)
    assert resumed_ids == ["cardbuild_stuck"]
    await runner.drain()

    assert resumed_seen == ["cardbuild_stuck"]
    updated = await job_repo.get_job("cardbuild_stuck")
    assert updated is not None and updated.status == BuildJobStatus.COMPLETED


async def test_list_cards_uuid_cursor_pagination_and_filters() -> None:
    card_bank = FakeCardBank()
    ids = sorted(str(uuid.uuid4()) for _ in range(5))
    for i, cid in enumerate(ids):
        card = Card(
            card_id=cid,
            skill_ids=("postgresql",) if i < 4 else ("python",),
            kind=CardKind.MAIN if i < 3 else CardKind.PROBE,
            question_text=f"Question {i}",
            difficulty=2,
            nuggets=(
                Nugget(
                    nugget_id=f"n-{i}",
                    card_id=cid,
                    text=f"Nugget {i}",
                    importance=NuggetImportance.CORE,
                    chunk_ids=("c1",),
                    verified=True,
                ),
            ),
        )
        await card_bank.save_card(card)

    service = AdminService(
        kb_repo=FakeKbRepository(),
        card_bank=card_bank,
        job_repo=FakeJobRepository(),
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
    )

    # Invalid cursor shape rejected
    with pytest.raises(ValidationError, match="Invalid page_token"):
        await service.list_cards(page_token="bad cursor with spaces!")

    # Page 1
    p1 = await service.list_cards(page_size=2, skill_id="postgresql")
    assert len(p1.cards) == 2
    assert p1.total_size == 4
    assert p1.next_page_token == p1.cards[-1].card_id
    assert len(p1.cards[0].nuggets) == 1

    # Page 2
    p2 = await service.list_cards(page_size=2, page_token=p1.next_page_token, skill_id="postgresql")
    assert len(p2.cards) == 2
    assert p2.next_page_token == ""
    assert [c.card_id for c in p1.cards + p2.cards] == ids[:4]

    # Filter by kind
    probes = await service.list_cards(kind=CardKind.PROBE)
    assert len(probes.cards) == 2


async def test_list_cards_card_id_cursor_pagination() -> None:
    card_bank = FakeCardBank()
    ids = ["card_0a1b2c3d4e5f", "card_1c327bfbd9cd", "card_2f9988776655"]
    for i, cid in enumerate(ids):
        await card_bank.save_card(
            Card(
                card_id=cid,
                skill_ids=("postgresql",),
                kind=CardKind.MAIN,
                question_text=f"Question {i}",
                difficulty=2,
            )
        )

    service = AdminService(
        kb_repo=FakeKbRepository(),
        card_bank=card_bank,
        job_repo=FakeJobRepository(),
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
    )

    p1 = await service.list_cards(page_size=2)
    assert [c.card_id for c in p1.cards] == ids[:2]
    assert p1.total_size == 3
    assert p1.next_page_token == "card_1c327bfbd9cd"

    p2 = await service.list_cards(page_size=2, page_token=p1.next_page_token)
    assert [c.card_id for c in p2.cards] == ids[2:]
    assert p2.total_size == 3
    assert p2.next_page_token == ""

    with pytest.raises(ValidationError, match="Invalid page_token"):
        await service.list_cards(page_token="a" * 129)


async def test_reject_card_idempotent_and_excluded_from_default_list() -> None:
    card_bank = FakeCardBank()
    cid = str(uuid.uuid4())
    await card_bank.save_card(
        Card(
            card_id=cid,
            skill_ids=("postgresql",),
            kind=CardKind.MAIN,
            question_text="Explain MVCC",
            difficulty=3,
        )
    )
    service = AdminService(
        kb_repo=FakeKbRepository(),
        card_bank=card_bank,
        job_repo=FakeJobRepository(),
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
    )

    first = await service.reject_card(cid, reason="Outdated")
    assert first.is_rejected
    assert first.rejected_at is not None

    # Idempotent second call preserves original rejected_at
    second = await service.reject_card(cid, reason="Another reason")
    assert second.rejected_at == first.rejected_at

    # Excluded by default, visible when include_rejected=True
    active = await service.list_cards(include_rejected=False)
    assert active.cards == []
    all_cards = await service.list_cards(include_rejected=True)
    assert len(all_cards.cards) == 1
    assert all_cards.cards[0].is_rejected

    with pytest.raises(NotFoundError):
        await service.reject_card(str(uuid.uuid4()), reason="missing")


async def test_c3_job_runner_single_worker_and_bounded_queue() -> None:
    """C3 regression: InProcessJobRunner uses 1 worker and raises ConflictError when queue full."""
    runner = InProcessJobRunner(max_queue_size=1)
    gate = asyncio.Event()
    order: list[str] = []

    async def _job1() -> None:
        order.append("start_1")
        await gate.wait()
        order.append("end_1")

    async def _job2() -> None:
        order.append("start_2")
        order.append("end_2")

    async def _job3() -> None:
        order.append("start_3")

    runner.submit_ingest("j1", _job1)
    # Yield once so the single worker pops j1 and blocks on gate
    await asyncio.sleep(0)
    # Queue now has 0 items; j2 fills the queue (maxsize=1)
    runner.submit_ingest("j2", _job2)
    # Queue is now full -> j3 must be rejected
    with pytest.raises(ConflictError, match="Job queue is full"):
        runner.submit_ingest("j3", _job3)

    gate.set()
    await runner.drain()
    # Single worker guarantees j1 finished before j2 started
    assert order == ["start_1", "end_1", "start_2", "end_2"]


async def test_c3_build_card_bank_passes_target_main_cards_per_skill() -> None:
    """C3 regression: AdminService.build_card_bank forwards target_main_cards_per_skill."""
    kb_repo = FakeKbRepository()
    await kb_repo.save_chunks(
        [
            Chunk(
                chunk_id="c-pg-1",
                document_id="doc-pg",
                parent_id=None,
                index_text="PostgreSQL B-Tree",
                heading_path="postgresql > btree",
                skills=("postgresql",),
            )
        ]
    )
    job_repo = FakeJobRepository()
    executor = _SlowCardBuildExecutor(job_repo)
    service = AdminService(
        kb_repo=kb_repo,
        card_bank=FakeCardBank(),
        job_repo=job_repo,
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
        card_build_executor=executor,
    )
    res = await service.build_card_bank(
        skill_ids=["postgresql"],
        target_main_cards_per_skill=7,
    )
    assert res.status == BuildJobStatus.COMPLETED
    assert len(executor.calls) == 1
    assert executor.calls[0][2] == 7


async def test_a5_build_card_bank_rejects_unknown_skills_and_empty_targets() -> None:
    """A5 regression: unknown skill_ids and empty KB targets fail with ValidationError."""
    kb_repo = FakeKbRepository()
    job_repo = FakeJobRepository()
    executor = _SlowCardBuildExecutor(job_repo)
    service = AdminService(
        kb_repo=kb_repo,
        card_bank=FakeCardBank(),
        job_repo=job_repo,
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=_make_skill_mapper(),
        card_build_executor=executor,
    )

    with pytest.raises(ValidationError, match="nonexistent_skill"):
        await service.build_card_bank(skill_ids=["postgresql", "nonexistent_skill"])

    with pytest.raises(ValidationError, match="No KB content"):
        await service.build_card_bank(skill_ids=["postgresql"])

    # Resume of an existing job is still allowed even if targets are empty
    await job_repo.create_job(
        BuildJob(
            job_id="cardbuild_existing",
            job_type=BuildJobType.CARD_BANK,
            status=BuildJobStatus.RUNNING,
            total_items=1,
        )
    )
    resumed = await service.build_card_bank(
        skill_ids=["postgresql"],
        resume_job_id="cardbuild_existing",
    )
    assert resumed.job_id == "cardbuild_existing"
    assert resumed.status == BuildJobStatus.COMPLETED
