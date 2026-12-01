"""gRPC servicer implementation for ai.AdminService (UC7 / FR8).

All RPCs require ADMIN role (enforced by AuthServerInterceptor).
"""

from __future__ import annotations

from datetime import UTC, datetime

import grpc
from ai import admin_service_pb2, admin_service_pb2_grpc, session_state_pb2
from common import common_pb2
from google.protobuf.timestamp_pb2 import Timestamp

from ai_service.application.admin.service import AdminService, DocumentPayload
from ai_service.domain.errors import (
    BudgetExceededError,
    ConflictError,
    ExternalServiceError,
    NotFoundError,
    PermissionDeniedError,
    UnauthenticatedError,
    ValidationError,
)
from ai_service.domain.models import (
    BuildJobStatus,
    BuildJobType,
    Card,
    CardKind,
    NuggetImportance,
)

_JOB_STATUS_TO_PB: dict[BuildJobStatus, admin_service_pb2.BuildJobStatus] = {
    BuildJobStatus.QUEUED: admin_service_pb2.BUILD_JOB_STATUS_QUEUED,
    BuildJobStatus.RUNNING: admin_service_pb2.BUILD_JOB_STATUS_RUNNING,
    BuildJobStatus.COMPLETED: admin_service_pb2.BUILD_JOB_STATUS_COMPLETED,
    BuildJobStatus.FAILED: admin_service_pb2.BUILD_JOB_STATUS_FAILED,
}

_JOB_TYPE_TO_PB: dict[BuildJobType, admin_service_pb2.BuildJobType] = {
    BuildJobType.INGEST: admin_service_pb2.BUILD_JOB_TYPE_INGEST,
    BuildJobType.CARD_BANK: admin_service_pb2.BUILD_JOB_TYPE_CARD_BANK,
}

_CARD_KIND_TO_PB: dict[CardKind, session_state_pb2.CardKind] = {
    CardKind.MAIN: session_state_pb2.CARD_KIND_MAIN,
    CardKind.PROBE: session_state_pb2.CARD_KIND_PROBE,
    CardKind.DIAGNOSE: session_state_pb2.CARD_KIND_DIAGNOSE,
}

_PB_TO_CARD_KIND: dict[int, CardKind | None] = {
    int(session_state_pb2.CARD_KIND_UNSPECIFIED): None,
    int(session_state_pb2.CARD_KIND_MAIN): CardKind.MAIN,
    int(session_state_pb2.CARD_KIND_PROBE): CardKind.PROBE,
    int(session_state_pb2.CARD_KIND_DIAGNOSE): CardKind.DIAGNOSE,
}

_IMPORTANCE_TO_PB: dict[NuggetImportance, common_pb2.NuggetImportance] = {
    NuggetImportance.CORE: common_pb2.NUGGET_IMPORTANCE_CORE,
    NuggetImportance.DETAIL: common_pb2.NUGGET_IMPORTANCE_DETAIL,
}


def _to_timestamp(dt: datetime | None) -> Timestamp | None:
    if dt is None:
        return None
    ts = Timestamp()
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    ts.FromDatetime(utc_dt)
    return ts


def _card_to_pb(card: Card) -> admin_service_pb2.AdminCard:
    pb = admin_service_pb2.AdminCard(
        card_id=card.card_id,
        skill_ids=list(card.skill_ids),
        kind=_CARD_KIND_TO_PB[card.kind],
        question_text=card.question_text,
        difficulty=card.difficulty,
        parent_card_id=card.parent_card_id or "",
        nuggets=[
            admin_service_pb2.AdminNugget(
                nugget_id=n.nugget_id,
                text=n.text,
                importance=_IMPORTANCE_TO_PB[n.importance],
                chunk_ids=list(n.chunk_ids),
                verified=n.verified,
            )
            for n in card.nuggets
        ],
        rejected=card.is_rejected,
    )
    if card.rejected_at is not None:
        ts = _to_timestamp(card.rejected_at)
        if ts is not None:
            pb.rejected_at.CopyFrom(ts)
    if card.created_at is not None:
        ts = _to_timestamp(card.created_at)
        if ts is not None:
            pb.created_at.CopyFrom(ts)
    return pb


class AdminServiceServicer(admin_service_pb2_grpc.AdminServiceServicer):
    """Implements ai.AdminService backed by AdminService application service."""

    def __init__(self, service: AdminService) -> None:
        self._service = service

    async def _abort_for_error(
        self, context: grpc.aio.ServicerContext, exc: Exception
    ) -> None:
        if isinstance(exc, ValidationError):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        elif isinstance(exc, NotFoundError):
            await context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        elif isinstance(exc, ConflictError):
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        elif isinstance(exc, UnauthenticatedError):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, str(exc))
        elif isinstance(exc, PermissionDeniedError):
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        elif isinstance(exc, BudgetExceededError):
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        elif isinstance(exc, ExternalServiceError):
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        else:
            raise exc

    async def IngestDocuments(
        self,
        request: admin_service_pb2.IngestDocumentsRequest,
        context: grpc.aio.ServicerContext,
    ) -> admin_service_pb2.IngestDocumentsResponse:
        docs = [
            DocumentPayload(
                document_id=d.document_id,
                title=d.title,
                content_markdown=d.content_markdown,
                source_url=d.source_url,
                license=d.license,
                attribution=d.attribution,
                hint_skill_ids=tuple(d.hint_skill_ids),
            )
            for d in request.documents
        ]
        try:
            result = await self._service.ingest_documents(
                docs,
                overwrite_existing=request.overwrite_existing,
            )
        except Exception as exc:
            await self._abort_for_error(context, exc)
            raise  # pragma: no cover

        return admin_service_pb2.IngestDocumentsResponse(
            job_id=result.job_id,
            status=_JOB_STATUS_TO_PB[result.status],
            documents_accepted=result.documents_accepted,
        )

    async def BuildCardBank(
        self,
        request: admin_service_pb2.BuildCardBankRequest,
        context: grpc.aio.ServicerContext,
    ) -> admin_service_pb2.BuildCardBankResponse:
        try:
            result = await self._service.build_card_bank(
                skill_ids=list(request.skill_ids),
                target_main_cards_per_skill=request.target_main_cards_per_skill,
                resume_job_id=request.resume_job_id,
            )
        except Exception as exc:
            await self._abort_for_error(context, exc)
            raise  # pragma: no cover

        return admin_service_pb2.BuildCardBankResponse(
            job_id=result.job_id,
            status=_JOB_STATUS_TO_PB[result.status],
        )

    async def ListCards(
        self,
        request: admin_service_pb2.ListCardsRequest,
        context: grpc.aio.ServicerContext,
    ) -> admin_service_pb2.ListCardsResponse:
        kind = _PB_TO_CARD_KIND.get(int(request.kind))
        page_size = request.page.page_size if request.HasField("page") else 0
        page_token = request.page.page_token if request.HasField("page") else ""
        try:
            result = await self._service.list_cards(
                page_size=page_size,
                page_token=page_token,
                skill_id=request.skill_id,
                kind=kind,
                include_rejected=request.include_rejected,
            )
        except Exception as exc:
            await self._abort_for_error(context, exc)
            raise  # pragma: no cover

        return admin_service_pb2.ListCardsResponse(
            cards=[_card_to_pb(c) for c in result.cards],
            page=common_pb2.PageResponse(
                next_page_token=result.next_page_token,
                total_size=result.total_size,
            ),
        )

    async def RejectCard(
        self,
        request: admin_service_pb2.RejectCardRequest,
        context: grpc.aio.ServicerContext,
    ) -> admin_service_pb2.RejectCardResponse:
        try:
            card = await self._service.reject_card(
                request.card_id,
                reason=request.reason,
            )
        except Exception as exc:
            await self._abort_for_error(context, exc)
            raise  # pragma: no cover

        resp = admin_service_pb2.RejectCardResponse(card_id=card.card_id)
        if card.rejected_at is not None:
            ts = _to_timestamp(card.rejected_at)
            if ts is not None:
                resp.rejected_at.CopyFrom(ts)
        return resp

    async def GetBuildJob(
        self,
        request: admin_service_pb2.GetBuildJobRequest,
        context: grpc.aio.ServicerContext,
    ) -> admin_service_pb2.GetBuildJobResponse:
        try:
            job = await self._service.get_build_job(request.job_id)
        except Exception as exc:
            await self._abort_for_error(context, exc)
            raise  # pragma: no cover

        resp = admin_service_pb2.GetBuildJobResponse(
            job_id=job.job_id,
            job_type=_JOB_TYPE_TO_PB[job.job_type],
            status=_JOB_STATUS_TO_PB[job.status],
            total_items=job.total_items,
            processed_items=job.processed_items,
            failed_items=job.failed_items,
            cards_created=job.cards_created,
            cards_verified=job.cards_verified,
            estimated_cost_usd=job.estimated_cost_usd,
            error_message=job.error_message,
        )
        if job.started_at is not None:
            ts = _to_timestamp(job.started_at)
            if ts is not None:
                resp.started_at.CopyFrom(ts)
        if job.finished_at is not None:
            ts = _to_timestamp(job.finished_at)
            if ts is not None:
                resp.finished_at.CopyFrom(ts)
        return resp
