"""gRPC servicer implementation for ai.SessionService (InitSession, ConductTurn, BuildReport)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import grpc
from ai import session_service_pb2, session_service_pb2_grpc
from common import common_pb2

from ai_service.application.session.conduct_turn import TurnGuardVerdict
from ai_service.application.session.proto_mapper import (
    SchemaVersionError,
    active_card_to_proto,
    nugget_evidence_to_proto,
    profile_from_proto,
    report_to_proto,
    session_state_from_proto,
    session_state_to_proto,
)
from ai_service.application.session.service import SessionApplicationService
from ai_service.domain.errors import (
    BudgetExceededError,
    ExternalServiceError,
    PermissionDeniedError,
    UnauthenticatedError,
    ValidationError,
)
from ai_service.domain.models import Chunk
from ai_service.domain.policy import PolicyAction

_T = TypeVar("_T")

_GUARD_TO_PB: dict[TurnGuardVerdict, common_pb2.GuardVerdict] = {
    TurnGuardVerdict.PASS: common_pb2.GUARD_VERDICT_PASS,
    TurnGuardVerdict.TOO_SHORT: common_pb2.GUARD_VERDICT_TOO_SHORT,
    TurnGuardVerdict.TOO_LONG: common_pb2.GUARD_VERDICT_TOO_LONG,
    TurnGuardVerdict.OFF_TOPIC: common_pb2.GUARD_VERDICT_OFF_TOPIC,
    TurnGuardVerdict.INJECTION: common_pb2.GUARD_VERDICT_INJECTION,
}

_ACTION_TO_PB: dict[PolicyAction, common_pb2.PolicyAction] = {
    PolicyAction.UNSPECIFIED: common_pb2.POLICY_ACTION_UNSPECIFIED,
    PolicyAction.ADVANCE: common_pb2.POLICY_ACTION_ADVANCE,
    PolicyAction.PROBE: common_pb2.POLICY_ACTION_PROBE,
    PolicyAction.DIAGNOSE: common_pb2.POLICY_ACTION_DIAGNOSE,
    PolicyAction.SWITCH_SKILL: common_pb2.POLICY_ACTION_SWITCH_SKILL,
    PolicyAction.REPEAT: common_pb2.POLICY_ACTION_REPEAT,
    PolicyAction.END_SESSION: common_pb2.POLICY_ACTION_END_SESSION,
}


def _chunk_to_proto(chunk: Chunk) -> common_pb2.ChunkRef:
    return common_pb2.ChunkRef(
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        document_title=chunk.document_id,
        heading_path=chunk.heading_path,
        text=chunk.index_text,
        skill_ids=list(chunk.skills),
        source_url="",
        license=chunk.license,
        attribution=chunk.attribution,
    )


async def _run_with_deadline(
    context: grpc.aio.ServicerContext,
    coro_factory: Callable[[], Awaitable[_T]],
) -> _T:
    """Execute an async operation while respecting the gRPC call deadline."""
    remaining = context.time_remaining()
    if remaining is not None and remaining <= 0:
        await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "gRPC deadline already exceeded")
    try:
        if remaining is not None:
            return await asyncio.wait_for(coro_factory(), timeout=remaining)
        return await coro_factory()
    except TimeoutError:
        await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "Request exceeded gRPC deadline")
    except SchemaVersionError as exc:
        await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
    except ValidationError as exc:
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
    except UnauthenticatedError as exc:
        await context.abort(grpc.StatusCode.UNAUTHENTICATED, str(exc))
    except PermissionDeniedError as exc:
        await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
    except BudgetExceededError as exc:
        await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
    except ExternalServiceError as exc:
        await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
    raise AssertionError("unreachable")  # pragma: no cover


class SessionServiceServicer(session_service_pb2_grpc.SessionServiceServicer):
    """Implements ai.SessionService backed by SessionApplicationService."""

    def __init__(
        self,
        service: SessionApplicationService,
        *,
        expected_schema_version: int = 1,
    ) -> None:
        self._service = service
        self._expected_schema_version = expected_schema_version

    async def InitSession(
        self,
        request: session_service_pb2.InitSessionRequest,
        context: grpc.aio.ServicerContext,
    ) -> session_service_pb2.InitSessionResponse:
        if not request.session_id.strip():
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "session_id is required")

        profile = profile_from_proto(request.profile)
        result = await _run_with_deadline(
            context,
            lambda: self._service.init_session(
                session_id=request.session_id,
                profile=profile,
                previously_asked_card_ids=list(request.previously_asked_card_ids),
                max_turns=request.max_turns or None,
            ),
        )

        resp = session_service_pb2.InitSessionResponse(
            state=session_state_to_proto(result.state),
            first_question=result.first_question,
            out_of_kb_skills=[
                common_pb2.SkillRef(skill_id=sid, name=name)
                for sid, name in result.out_of_kb_skills
            ],
            first_question_sources=[
                _chunk_to_proto(c) for c in result.first_question_sources
            ],
        )
        if result.state.current_card is not None:
            resp.first_card.CopyFrom(active_card_to_proto(result.state.current_card))
        return resp

    async def ConductTurn(
        self,
        request: session_service_pb2.ConductTurnRequest,
        context: grpc.aio.ServicerContext,
    ) -> session_service_pb2.ConductTurnResponse:
        async def _execute() -> session_service_pb2.ConductTurnResponse:
            state = session_state_from_proto(
                request.state,
                expected_schema_version=self._expected_schema_version,
            )
            result = await self._service.conduct_turn(
                request_id=request.request_id,
                state=state,
                answer_text=request.answer_text,
            )
            resp = session_service_pb2.ConductTurnResponse(
                state=session_state_to_proto(result.state),
                guard_verdict=_GUARD_TO_PB.get(
                    result.guard_verdict, common_pb2.GUARD_VERDICT_UNSPECIFIED
                ),
                guard_message=result.guard_message,
                action=_ACTION_TO_PB.get(
                    result.action, common_pb2.POLICY_ACTION_UNSPECIFIED
                ),
                turn_evidences=[
                    nugget_evidence_to_proto(ev) for ev in result.turn_evidences
                ],
                next_question=result.next_question,
                session_finished=result.session_finished,
                trace=session_service_pb2.TurnTraceSummary(
                    trace_id=result.trace.trace_id,
                    prompt_tokens=result.trace.prompt_tokens,
                    completion_tokens=result.trace.completion_tokens,
                    latency_ms=result.trace.latency_ms,
                    estimated_cost_usd=result.trace.estimated_cost_usd,
                ),
                retrieved_sources=[
                    _chunk_to_proto(c) for c in result.retrieved_sources
                ],
                next_question_sources=[
                    _chunk_to_proto(c) for c in result.next_question_sources
                ],
            )
            if result.state.current_card is not None:
                resp.next_card.CopyFrom(active_card_to_proto(result.state.current_card))
            return resp

        return await _run_with_deadline(context, _execute)

    async def BuildReport(
        self,
        request: session_service_pb2.BuildReportRequest,
        context: grpc.aio.ServicerContext,
    ) -> session_service_pb2.BuildReportResponse:
        async def _execute() -> session_service_pb2.BuildReportResponse:
            state = session_state_from_proto(
                request.state,
                expected_schema_version=self._expected_schema_version,
            )
            result = await self._service.build_report(state)
            chunk_refs = {
                cid: _chunk_to_proto(chunk)
                for cid, chunk in result.chunk_lookup.items()
            }
            return report_to_proto(
                result.report,
                chunk_lookup=chunk_refs,
                skill_names=result.skill_names,
                record=result.record,
            )

        return await _run_with_deadline(context, _execute)
