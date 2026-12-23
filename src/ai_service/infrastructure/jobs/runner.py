"""In-process asyncio job runner (single EC2, no Celery).

Constraints:
  - Single background worker processing jobs sequentially.
  - Bounded queue (`max_queue_size`), rejecting new submissions with ConflictError when full.
  - At most 1 CARD_BANK build job may run/be queued at a time.
  - Supports resuming RUNNING jobs on startup after a process restart.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from ai_service.domain.errors import ConflictError
from ai_service.domain.models import BuildJob, BuildJobStatus, BuildJobType
from ai_service.domain.ports import JobRepository

logger = logging.getLogger(__name__)

JobCoroFactory = Callable[[], Awaitable[None]]


class InProcessJobRunner:
    """Single-worker in-process asyncio runner with a bounded job queue."""

    def __init__(
        self,
        job_repo: JobRepository | None = None,
        *,
        max_queue_size: int = 32,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")
        self._job_repo = job_repo
        self._max_queue_size = max_queue_size
        self._queue: asyncio.Queue[tuple[str, BuildJobType, JobCoroFactory]] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._futures: dict[str, asyncio.Future[None]] = {}
        self._worker_task: asyncio.Task[None] | None = None
        self._active_card_build_job_id: str | None = None

    @property
    def max_queue_size(self) -> int:
        return self._max_queue_size

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def is_card_build_running(self) -> bool:
        if self._active_card_build_job_id is None:
            return False
        fut = self._futures.get(self._active_card_build_job_id)
        if fut is None or fut.done():
            self._active_card_build_job_id = None
            return False
        return True

    @property
    def active_card_build_job_id(self) -> str | None:
        return self._active_card_build_job_id if self.is_card_build_running() else None

    def _ensure_worker_started(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(
                self._worker_loop(),
                name="in-process-job-worker",
            )

    def _enqueue(
        self,
        job_id: str,
        job_type: BuildJobType,
        coro_factory: JobCoroFactory,
    ) -> None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        try:
            self._queue.put_nowait((job_id, job_type, coro_factory))
        except asyncio.QueueFull as exc:
            raise ConflictError(
                f"Job queue is full (max_queue_size={self._max_queue_size})"
            ) from exc
        self._futures[job_id] = fut
        self._ensure_worker_started()

    def submit_ingest(self, job_id: str, coro_factory: JobCoroFactory) -> None:
        """Enqueue an ingestion job for the single background worker."""
        self._enqueue(job_id, BuildJobType.INGEST, coro_factory)

    def submit_card_build(self, job_id: str, coro_factory: JobCoroFactory) -> None:
        """Enqueue a card-bank build job; rejects if one is already active or queue is full."""
        if self.is_card_build_running():
            raise ConflictError(
                f"A card-bank build job is already running: {self._active_card_build_job_id}"
            )
        self._active_card_build_job_id = job_id
        try:
            self._enqueue(job_id, BuildJobType.CARD_BANK, coro_factory)
        except Exception:
            self._active_card_build_job_id = None
            raise

    async def resume_running_jobs(
        self,
        running_jobs: list[BuildJob],
        resume_handler: Callable[[BuildJob], Awaitable[None]],
    ) -> list[str]:
        """Resume jobs left in RUNNING or QUEUED state after a process restart/kill."""
        resumed_ids: list[str] = []
        for job in running_jobs:
            if job.status not in (BuildJobStatus.RUNNING, BuildJobStatus.QUEUED):
                continue

            def _make_factory(target: BuildJob) -> JobCoroFactory:
                async def _run() -> None:
                    await resume_handler(target)

                return _run

            if job.job_type == BuildJobType.CARD_BANK:
                if self.is_card_build_running():
                    logger.warning(
                        "Skipping resume of card-bank job %s because %s is already active",
                        job.job_id,
                        self._active_card_build_job_id,
                    )
                    continue
                self.submit_card_build(job.job_id, _make_factory(job))
            else:
                self.submit_ingest(job.job_id, _make_factory(job))
            resumed_ids.append(job.job_id)
        return resumed_ids

    async def wait_for_job(self, job_id: str) -> None:
        """Await completion of a submitted job (useful for tests/shutdown)."""
        fut = self._futures.get(job_id)
        if fut is not None:
            await fut

    async def drain(self) -> None:
        """Await all queued and running background jobs, then stop the worker."""
        await self._queue.join()
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None

    async def _worker_loop(self) -> None:
        while True:
            job_id, job_type, coro_factory = await self._queue.get()
            try:
                await self._run_guarded(job_id, job_type, coro_factory)
            finally:
                self._on_done(job_id, job_type)
                fut = self._futures.get(job_id)
                if fut is not None and not fut.done():
                    fut.set_result(None)
                self._queue.task_done()

    async def _run_guarded(
        self,
        job_id: str,
        job_type: BuildJobType,
        coro_factory: JobCoroFactory,
    ) -> None:
        try:
            await coro_factory()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Background job %s (%s) failed", job_id, job_type.value)
            if self._job_repo is not None:
                existing = await self._job_repo.get_job(job_id)
                if existing is not None and existing.status not in (
                    BuildJobStatus.COMPLETED,
                    BuildJobStatus.FAILED,
                ):
                    await self._job_repo.update_job(
                        BuildJob(
                            job_id=existing.job_id,
                            job_type=existing.job_type,
                            status=BuildJobStatus.FAILED,
                            total_items=existing.total_items,
                            processed_items=existing.processed_items,
                            failed_items=existing.failed_items + 1,
                            cards_created=existing.cards_created,
                            cards_verified=existing.cards_verified,
                            estimated_cost_usd=existing.estimated_cost_usd,
                            error_message=str(exc),
                            started_at=existing.started_at,
                            finished_at=datetime.now(UTC),
                        )
                    )

    def _on_done(self, job_id: str, job_type: BuildJobType) -> None:
        if job_type == BuildJobType.CARD_BANK and self._active_card_build_job_id == job_id:
            self._active_card_build_job_id = None
