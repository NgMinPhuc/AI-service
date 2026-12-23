"""Focused test for resuming QUEUED build jobs on restart."""

from __future__ import annotations

import pytest

from ai_service.domain.models import BuildJob, BuildJobStatus, BuildJobType
from ai_service.infrastructure.jobs.runner import InProcessJobRunner


@pytest.mark.asyncio
async def test_resume_running_jobs_picks_up_queued_and_running_jobs() -> None:
    runner = InProcessJobRunner()
    resumed_seen: list[str] = []

    async def _handler(job: BuildJob) -> None:
        resumed_seen.append(job.job_id)

    jobs = [
        BuildJob(
            job_id="job-queued-1",
            job_type=BuildJobType.INGEST,
            status=BuildJobStatus.QUEUED,
        ),
        BuildJob(
            job_id="job-running-1",
            job_type=BuildJobType.CARD_BANK,
            status=BuildJobStatus.RUNNING,
        ),
        BuildJob(
            job_id="job-done-1",
            job_type=BuildJobType.INGEST,
            status=BuildJobStatus.COMPLETED,
        ),
    ]

    resumed_ids = await runner.resume_running_jobs(jobs, _handler)
    await runner.drain()

    assert resumed_ids == ["job-queued-1", "job-running-1"]
    assert resumed_seen == ["job-queued-1", "job-running-1"]
