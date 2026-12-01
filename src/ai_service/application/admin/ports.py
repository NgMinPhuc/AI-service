"""Application-layer protocols for AdminService dependencies."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Protocol

from ai_service.application.card_build.runner import CardBuildReport
from ai_service.domain.models import Chunk, ParentChunk


class DocumentChunker(Protocol):
    """Chunks a Markdown document into indexed child chunks and parent chunks."""

    def chunk_markdown(
        self,
        *,
        document_id: str,
        title: str,
        content_markdown: str,
        skill_ids: tuple[str, ...],
        license_spdx: str,
        attribution: str,
    ) -> tuple[list[Chunk], list[ParentChunk]]: ...


class BackgroundJobDispatcher(Protocol):
    """Schedules background ingest and card-build coroutines."""

    def is_card_build_running(self) -> bool: ...

    def submit_ingest(self, job_id: str, coro_factory: Callable[[], Awaitable[None]]) -> None: ...

    def submit_card_build(
        self, job_id: str, coro_factory: Callable[[], Awaitable[None]]
    ) -> None: ...


class CardBuildExecutor(Protocol):
    """Executes the resumable Corrective RAG card-build workflow."""

    async def run(
        self,
        *,
        targets: list[tuple[str, str]],
        job_id: str | None = None,
        max_budget_usd: float | None = None,
    ) -> CardBuildReport: ...
