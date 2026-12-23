"""Focused tests for B4: shared NUL validation and internal error sanitization."""

from __future__ import annotations

import logging
from typing import Any

import grpc
import pytest
from ai import admin_service_pb2, knowledge_service_pb2, session_service_pb2
from common import common_pb2

from ai_service.api.grpc.interceptors import (
    RequestValidationAndErrorInterceptor,
    find_nul_field,
)


class _DummyContext:
    def __init__(self) -> None:
        self.code: grpc.StatusCode | None = None
        self.details: str | None = None

    async def abort(self, code: grpc.StatusCode, details: str) -> None:
        self.code = code
        self.details = details
        raise grpc.aio.AbortError(code, details)


class _DummyCallDetails:
    def __init__(self, method: str) -> None:
        self.method = method
        self.invocation_metadata = ()


def test_find_nul_field_detects_scalar_repeated_and_nested() -> None:
    # Clean message
    clean = admin_service_pb2.RejectCardRequest(card_id="card-1", reason="bad")
    assert find_nul_field(clean) is None

    # Scalar string
    scalar = admin_service_pb2.RejectCardRequest(card_id="card\x001", reason="bad")
    assert find_nul_field(scalar) == "card_id"

    # Repeated string
    repeated = knowledge_service_pb2.EmbedTextsRequest(texts=["ok", "bad\x00text"])
    assert find_nul_field(repeated) == "texts[1]"

    # Nested message
    nested = admin_service_pb2.ListCardsRequest(
        page=common_pb2.PageRequest(page_size=10, page_token="tok\x00en")
    )
    assert find_nul_field(nested) == "page.page_token"

    # Repeated nested message
    rep_nested = admin_service_pb2.IngestDocumentsRequest(
        documents=[
            admin_service_pb2.DocumentInput(document_id="d1", title="ok"),
            admin_service_pb2.DocumentInput(document_id="d2", title="bad\x00title"),
        ]
    )
    assert find_nul_field(rep_nested) == "documents[1].title"


@pytest.mark.asyncio
async def test_interceptor_rejects_nul_with_invalid_argument() -> None:
    interceptor = RequestValidationAndErrorInterceptor()
    called = False

    async def _handler(req: Any, ctx: Any) -> Any:
        nonlocal called
        called = True
        return req

    async def _continuation(_details: Any) -> grpc.RpcMethodHandler:
        return grpc.unary_unary_rpc_method_handler(_handler)

    wrapped = await interceptor.intercept_service(
        _continuation, _DummyCallDetails("/ai.SessionService/ConductTurn")
    )
    assert wrapped is not None and wrapped.unary_unary is not None

    ctx = _DummyContext()
    req = session_service_pb2.ConductTurnRequest(
        request_id="req-1",
        answer_text="hello\x00world",
    )
    with pytest.raises(grpc.aio.AbortError):
        await wrapped.unary_unary(req, ctx)

    assert not called
    assert ctx.code == grpc.StatusCode.INVALID_ARGUMENT
    assert ctx.details is not None
    assert "answer_text" in ctx.details


@pytest.mark.asyncio
async def test_interceptor_hides_unhandled_exception_and_logs_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    interceptor = RequestValidationAndErrorInterceptor()

    async def _boom(req: Any, ctx: Any) -> Any:
        raise RuntimeError("secret db password=hunter2")

    async def _continuation(_details: Any) -> grpc.RpcMethodHandler:
        return grpc.unary_unary_rpc_method_handler(_boom)

    wrapped = await interceptor.intercept_service(
        _continuation, _DummyCallDetails("/ai.AdminService/GetBuildJob")
    )
    assert wrapped is not None and wrapped.unary_unary is not None

    ctx = _DummyContext()
    req = admin_service_pb2.GetBuildJobRequest(job_id="job-1")
    with caplog.at_level(logging.ERROR), pytest.raises(grpc.aio.AbortError):
        await wrapped.unary_unary(req, ctx)

    assert ctx.code == grpc.StatusCode.INTERNAL
    assert ctx.details == "Internal server error"
    assert "hunter2" not in ctx.details
    error_logs = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(error_logs) == 1
