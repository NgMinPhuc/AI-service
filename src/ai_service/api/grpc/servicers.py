"""gRPC servicer stubs for SessionService, KnowledgeService, and AdminService.

All RPCs currently return UNIMPLEMENTED; business logic is added in plans 002-007.
"""

from __future__ import annotations

from typing import Any

import grpc
from ai import (
    admin_service_pb2,
    admin_service_pb2_grpc,
    knowledge_service_pb2,
    knowledge_service_pb2_grpc,
    session_service_pb2,
    session_service_pb2_grpc,
)


class SessionServiceServicer(session_service_pb2_grpc.SessionServiceServicer):
    """Stub servicer for ai.SessionService (called by Interview-service with SERVICE role)."""

    async def InitSession(
        self,
        request: session_service_pb2.InitSessionRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "InitSession not implemented yet")

    async def ConductTurn(
        self,
        request: session_service_pb2.ConductTurnRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "ConductTurn not implemented yet")

    async def BuildReport(
        self,
        request: session_service_pb2.BuildReportRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "BuildReport not implemented yet")


class KnowledgeServiceServicer(knowledge_service_pb2_grpc.KnowledgeServiceServicer):
    """Stub servicer for ai.KnowledgeService (called by CV-service)."""

    async def GetSkillChunks(
        self,
        request: knowledge_service_pb2.GetSkillChunksRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "GetSkillChunks not implemented yet")

    async def EmbedTexts(
        self,
        request: knowledge_service_pb2.EmbedTextsRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "EmbedTexts not implemented yet")


class AdminServiceServicer(admin_service_pb2_grpc.AdminServiceServicer):
    """Stub servicer for ai.AdminService (exposed via Traefik, requires ADMIN role)."""

    async def IngestDocuments(
        self,
        request: admin_service_pb2.IngestDocumentsRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "IngestDocuments not implemented yet")

    async def BuildCardBank(
        self,
        request: admin_service_pb2.BuildCardBankRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "BuildCardBank not implemented yet")

    async def ListCards(
        self,
        request: admin_service_pb2.ListCardsRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "ListCards not implemented yet")

    async def RejectCard(
        self,
        request: admin_service_pb2.RejectCardRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "RejectCard not implemented yet")

    async def GetBuildJob(
        self,
        request: admin_service_pb2.GetBuildJobRequest,
        context: grpc.aio.ServicerContext,
    ) -> Any:
        await context.abort(grpc.StatusCode.UNIMPLEMENTED, "GetBuildJob not implemented yet")
