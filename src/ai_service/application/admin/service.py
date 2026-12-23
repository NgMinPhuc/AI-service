"""AdminService application use cases (UC7 / FR8).

Implements:
  - IngestDocuments: license check, size/count limits, chunk -> skill tag -> embed -> upsert
  - BuildCardBank: triggers/resumes offline card-build workflow (max 1 concurrent)
  - GetBuildJob: reads job progress & cost
  - ListCards: UUID cursor pagination, filters, with nuggets
  - RejectCard: idempotent soft-delete
"""

from __future__ import annotations

import hashlib
import inspect
import re
import uuid
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from ai_service.application.admin.license import validate_license
from ai_service.application.admin.ports import (
    BackgroundJobDispatcher,
    CardBuildExecutor,
    DocumentChunker,
)
from ai_service.application.knowledge.skill_mapper import SkillMapper
from ai_service.domain.errors import ConflictError, NotFoundError, ValidationError
from ai_service.domain.models import (
    BuildJob,
    BuildJobItem,
    BuildJobStatus,
    BuildJobType,
    Card,
    CardKind,
    Document,
)
from ai_service.domain.ports import CardBank, Embedder, JobRepository, KbRepository

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_+.#-]*", re.IGNORECASE)
_CARD_ID_CURSOR_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


@dataclass(frozen=True)
class AdminServiceConfig:
    max_documents_per_request: int = 20
    max_document_bytes: int = 512_000
    default_target_main_cards_per_skill: int = 5
    default_page_size: int = 20
    max_page_size: int = 100
    chunks_per_skill_for_build: int = 20


@dataclass(frozen=True)
class DocumentPayload:
    document_id: str
    title: str
    content_markdown: str
    source_url: str = ""
    license: str = ""
    attribution: str = ""
    hint_skill_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class IngestResult:
    job_id: str
    status: BuildJobStatus
    documents_accepted: int


@dataclass(frozen=True)
class BuildCardBankResult:
    job_id: str
    status: BuildJobStatus


@dataclass(frozen=True)
class ListCardsResult:
    cards: list[Card]
    next_page_token: str
    total_size: int


class AdminService:
    """Application service backing ai.AdminService RPCs."""

    def __init__(
        self,
        *,
        kb_repo: KbRepository,
        card_bank: CardBank,
        job_repo: JobRepository,
        embedder: Embedder,
        chunker: DocumentChunker,
        skill_mapper: SkillMapper,
        job_dispatcher: BackgroundJobDispatcher | None = None,
        card_build_executor: CardBuildExecutor | None = None,
        config: AdminServiceConfig | None = None,
    ) -> None:
        self._kb_repo = kb_repo
        self._card_bank = card_bank
        self._job_repo = job_repo
        self._embedder = embedder
        self._chunker = chunker
        self._skill_mapper = skill_mapper
        self._job_dispatcher = job_dispatcher
        self._card_build_executor = card_build_executor
        self._config = config or AdminServiceConfig()
        self._ingested_hashes: dict[str, str] = {}

    async def ingest_documents(
        self,
        documents: list[DocumentPayload],
        *,
        overwrite_existing: bool = False,
    ) -> IngestResult:
        if not documents:
            raise ValidationError("At least one document is required")
        if len(documents) > self._config.max_documents_per_request:
            raise ValidationError(
                f"Too many documents: {len(documents)} exceeds limit "
                f"{self._config.max_documents_per_request}"
            )

        validated_docs: list[DocumentPayload] = []
        for idx, doc in enumerate(documents):
            doc_id = doc.document_id.strip()
            if not doc_id:
                raise ValidationError(f"documents[{idx}].document_id is required")
            if not doc.title.strip():
                raise ValidationError(f"documents[{idx}].title is required")
            if not doc.content_markdown.strip():
                raise ValidationError(f"documents[{idx}].content_markdown is required")
            size_bytes = len(doc.content_markdown.encode("utf-8"))
            if size_bytes > self._config.max_document_bytes:
                raise ValidationError(
                    f"documents[{idx}] ({doc_id}) exceeds max size "
                    f"({size_bytes} > {self._config.max_document_bytes} bytes)"
                )
            normalized_license = validate_license(doc.license)
            validated_docs.append(
                replace(
                    doc,
                    document_id=doc_id,
                    title=doc.title.strip(),
                    license=normalized_license,
                )
            )

        job_id = f"ingest_{uuid.uuid4().hex[:12]}"
        job = BuildJob(
            job_id=job_id,
            job_type=BuildJobType.INGEST,
            status=BuildJobStatus.QUEUED,
            total_items=len(validated_docs),
        )
        await self._job_repo.create_job(job)

        async def _run_ingest() -> None:
            await self._execute_ingest_job(
                job_id=job_id,
                documents=validated_docs,
                overwrite_existing=overwrite_existing,
            )

        if self._job_dispatcher is not None:
            self._job_dispatcher.submit_ingest(job_id, _run_ingest)
            return IngestResult(
                job_id=job_id,
                status=BuildJobStatus.QUEUED,
                documents_accepted=len(validated_docs),
            )

        await _run_ingest()
        final = await self._job_repo.get_job(job_id)
        return IngestResult(
            job_id=job_id,
            status=final.status if final is not None else BuildJobStatus.COMPLETED,
            documents_accepted=len(validated_docs),
        )

    async def _execute_ingest_job(
        self,
        *,
        job_id: str,
        documents: list[DocumentPayload],
        overwrite_existing: bool,
    ) -> None:
        started_at = datetime.now(UTC)
        await self._job_repo.update_job(
            BuildJob(
                job_id=job_id,
                job_type=BuildJobType.INGEST,
                status=BuildJobStatus.RUNNING,
                total_items=len(documents),
                started_at=started_at,
            )
        )

        processed = 0
        failed = 0
        last_error = ""

        for doc in documents:
            content_hash = hashlib.sha256(doc.content_markdown.encode("utf-8")).hexdigest()
            if not overwrite_existing and doc.document_id in self._ingested_hashes:
                processed += 1
                await self._job_repo.upsert_item(
                    BuildJobItem(
                        item_id=f"item_{uuid.uuid4().hex[:12]}",
                        job_id=job_id,
                        target_key=doc.document_id,
                        status=BuildJobStatus.COMPLETED,
                        metadata={"outcome": "skipped_existing"},
                    )
                )
                continue

            try:
                skill_ids = self._resolve_document_skills(doc)
                chunks, parents = self._chunker.chunk_markdown(
                    document_id=doc.document_id,
                    title=doc.title,
                    content_markdown=doc.content_markdown,
                    skill_ids=skill_ids,
                    license_spdx=doc.license,
                    attribution=doc.attribution,
                )

                if chunks:
                    embeddings = await self._embedder.embed_texts([c.index_text for c in chunks])
                    chunks = [
                        replace(chunk, embedding=tuple(vec))
                        for chunk, vec in zip(chunks, embeddings, strict=True)
                    ]

                domain_doc = Document(
                    document_id=doc.document_id,
                    title=doc.title,
                    source_url=doc.source_url,
                    license=doc.license,
                    attribution=doc.attribution,
                    content_hash=content_hash,
                    hint_skill_ids=skill_ids,
                    created_at=datetime.now(UTC),
                )
                await self._kb_repo.upsert_document(domain_doc)
                if parents:
                    await self._kb_repo.save_parent_chunks(parents)
                if chunks:
                    await self._kb_repo.save_chunks(chunks)

                self._ingested_hashes[doc.document_id] = content_hash
                processed += 1
                await self._job_repo.upsert_item(
                    BuildJobItem(
                        item_id=f"item_{uuid.uuid4().hex[:12]}",
                        job_id=job_id,
                        target_key=doc.document_id,
                        status=BuildJobStatus.COMPLETED,
                        metadata={
                            "outcome": "ingested",
                            "chunks": str(len(chunks)),
                            "parents": str(len(parents)),
                        },
                    )
                )
            except Exception as exc:
                failed += 1
                last_error = str(exc)
                await self._job_repo.upsert_item(
                    BuildJobItem(
                        item_id=f"item_{uuid.uuid4().hex[:12]}",
                        job_id=job_id,
                        target_key=doc.document_id,
                        status=BuildJobStatus.FAILED,
                        error_message=last_error,
                    )
                )

        final_status = (
            BuildJobStatus.FAILED if failed > 0 and processed == 0 else BuildJobStatus.COMPLETED
        )
        await self._job_repo.update_job(
            BuildJob(
                job_id=job_id,
                job_type=BuildJobType.INGEST,
                status=final_status,
                total_items=len(documents),
                processed_items=processed,
                failed_items=failed,
                error_message=last_error if final_status == BuildJobStatus.FAILED else "",
                started_at=started_at,
                finished_at=datetime.now(UTC),
            )
        )

    def _resolve_document_skills(self, doc: DocumentPayload) -> tuple[str, ...]:
        """Use the skills the admin named; guess from the title and opening text only without them.

        Guessing on top of a hint tags a MySQL page with every tool it happens to mention.
        """
        resolved: list[str] = []
        seen: set[str] = set()

        for hint in doc.hint_skill_ids:
            canonical = self._skill_mapper.resolve_one(hint)
            if canonical and canonical not in seen:
                seen.add(canonical)
                resolved.append(canonical)
        if resolved:
            return tuple(resolved)

        # Match aliases/canonical IDs in title and first 2000 chars of content
        sample = f"{doc.title} {doc.content_markdown[:2000]}"
        for token in _WORD_RE.findall(sample):
            canonical = self._skill_mapper.resolve_one(token)
            if canonical and canonical not in seen:
                seen.add(canonical)
                resolved.append(canonical)

        return tuple(resolved)

    async def build_card_bank(
        self,
        *,
        skill_ids: list[str] | None = None,
        target_main_cards_per_skill: int = 0,
        resume_job_id: str = "",
    ) -> BuildCardBankResult:
        if self._card_build_executor is None:
            raise ValidationError("Card-build executor is not configured")

        if self._job_dispatcher is not None and self._job_dispatcher.is_card_build_running():
            raise ConflictError("A card-bank build job is already running")

        if target_main_cards_per_skill < 0:
            raise ValidationError("target_main_cards_per_skill must be >= 0")

        resolved_job_id = resume_job_id.strip()
        is_resume = bool(resolved_job_id)
        if resolved_job_id:
            existing = await self._job_repo.get_job(resolved_job_id)
            if existing is None:
                raise NotFoundError(f"Build job {resolved_job_id!r} not found")
            if existing.job_type != BuildJobType.CARD_BANK:
                raise ValidationError(
                    f"Job {resolved_job_id!r} is type {existing.job_type.value}, expected card_bank"
                )
        else:
            resolved_job_id = f"cardbuild_{uuid.uuid4().hex[:12]}"

        requested_skills = [s.strip().lower() for s in (skill_ids or []) if s.strip()]
        if requested_skills:
            unknown_skills = sorted(
                {s for s in requested_skills if s not in self._skill_mapper.canonical_ids}
            )
            if unknown_skills:
                raise ValidationError(f"Unknown skill_ids: {', '.join(unknown_skills)}")
        else:
            requested_skills = sorted(self._skill_mapper.canonical_ids)

        targets = await self._collect_card_build_targets(requested_skills)
        if not is_resume and not targets:
            raise ValidationError(
                f"No KB content found for skills: {', '.join(requested_skills)}"
            )

        if not is_resume:
            await self._job_repo.create_job(
                BuildJob(
                    job_id=resolved_job_id,
                    job_type=BuildJobType.CARD_BANK,
                    status=BuildJobStatus.QUEUED,
                    total_items=len(targets),
                )
            )

        executor = self._card_build_executor
        effective_cards_per_skill = (
            target_main_cards_per_skill
            if target_main_cards_per_skill > 0
            else self._config.default_target_main_cards_per_skill
        )

        async def _invoke_executor() -> Any:
            kwargs: dict[str, Any] = {"targets": targets, "job_id": resolved_job_id}
            if "cards_per_skill" in inspect.signature(executor.run).parameters:
                kwargs["cards_per_skill"] = effective_cards_per_skill
            return await executor.run(**kwargs)

        async def _run_card_build() -> None:
            await _invoke_executor()

        if self._job_dispatcher is not None:
            self._job_dispatcher.submit_card_build(resolved_job_id, _run_card_build)
            return BuildCardBankResult(job_id=resolved_job_id, status=BuildJobStatus.QUEUED)

        report = await _invoke_executor()
        return BuildCardBankResult(job_id=report.job_id, status=report.status)

    async def _collect_card_build_targets(self, skill_ids: list[str]) -> list[tuple[str, str]]:
        grouped = await self._kb_repo.get_skill_chunks(
            skill_ids,
            limit_per_skill=self._config.chunks_per_skill_for_build,
        )
        targets: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for skill_id in skill_ids:
            for chunk in grouped.get(skill_id, []):
                key = (skill_id, chunk.heading_path)
                if key not in seen:
                    seen.add(key)
                    targets.append(key)
        return targets

    async def get_build_job(self, job_id: str) -> BuildJob:
        cleaned = job_id.strip()
        if not cleaned:
            raise ValidationError("job_id is required")
        job = await self._job_repo.get_job(cleaned)
        if job is None:
            raise NotFoundError(f"Build job {cleaned!r} not found")
        return job

    async def list_cards(
        self,
        *,
        page_size: int = 0,
        page_token: str = "",
        skill_id: str = "",
        kind: CardKind | None = None,
        include_rejected: bool = False,
    ) -> ListCardsResult:
        if page_size < 0:
            raise ValidationError("page_size must be >= 0")
        effective_size = (
            self._config.default_page_size
            if page_size == 0
            else min(page_size, self._config.max_page_size)
        )

        cursor = page_token.strip()
        if cursor and not _CARD_ID_CURSOR_RE.fullmatch(cursor):
            raise ValidationError(
                f"Invalid page_token {cursor!r}: must be 1-128 characters matching [A-Za-z0-9_-]"
            )

        normalized_skill = skill_id.strip().lower() or None
        all_cards, total_size = await self._card_bank.list_cards(
            skill_id=normalized_skill,
            kind=kind,
            include_rejected=include_rejected,
            limit=10_000,
            offset=0,
        )
        all_cards.sort(key=lambda c: c.card_id)

        filtered = [c for c in all_cards if c.card_id > cursor] if cursor else all_cards

        page_cards = filtered[:effective_size]
        has_more = len(filtered) > effective_size
        next_token = page_cards[-1].card_id if (has_more and page_cards) else ""

        return ListCardsResult(
            cards=page_cards,
            next_page_token=next_token,
            total_size=total_size,
        )

    async def reject_card(self, card_id: str, reason: str = "") -> Card:
        cleaned = card_id.strip()
        if not cleaned:
            raise ValidationError("card_id is required")
        existing = await self._card_bank.get_card(cleaned)
        if existing is None:
            raise NotFoundError(f"Card {cleaned!r} not found")
        if existing.is_rejected:
            return existing
        return await self._card_bank.reject_card(cleaned, reason.strip())
