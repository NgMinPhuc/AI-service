"""gRPC aio server builder with health check, dev-only reflection, and interceptors."""

from __future__ import annotations

from collections.abc import Sequence

import grpc
from ai import (
    admin_service_pb2,
    admin_service_pb2_grpc,
    knowledge_service_pb2,
    knowledge_service_pb2_grpc,
    session_service_pb2,
    session_service_pb2_grpc,
)
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

from ai_service.api.grpc.interceptors import RequestValidationAndErrorInterceptor

SERVICE_NAMES = (
    session_service_pb2.DESCRIPTOR.services_by_name["SessionService"].full_name,
    knowledge_service_pb2.DESCRIPTOR.services_by_name["KnowledgeService"].full_name,
    admin_service_pb2.DESCRIPTOR.services_by_name["AdminService"].full_name,
)


def build_grpc_server(
    *,
    session_servicer: session_service_pb2_grpc.SessionServiceServicer,
    knowledge_servicer: knowledge_service_pb2_grpc.KnowledgeServiceServicer,
    admin_servicer: admin_service_pb2_grpc.AdminServiceServicer,
    port: int,
    interceptors: Sequence[grpc.aio.ServerInterceptor] = (),
    enable_reflection: bool = False,
) -> tuple[grpc.aio.Server, int]:
    """Create and configure the gRPC aio server, binding to [::]:port."""
    all_interceptors = [*interceptors, RequestValidationAndErrorInterceptor()]
    server = grpc.aio.server(interceptors=all_interceptors)

    session_service_pb2_grpc.add_SessionServiceServicer_to_server(session_servicer, server)  # type: ignore[no-untyped-call]
    knowledge_service_pb2_grpc.add_KnowledgeServiceServicer_to_server(knowledge_servicer, server)  # type: ignore[no-untyped-call]
    admin_service_pb2_grpc.add_AdminServiceServicer_to_server(admin_servicer, server)  # type: ignore[no-untyped-call]

    health_servicer = health.aio.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    if enable_reflection:
        reflection_names = (
            *SERVICE_NAMES,
            health.SERVICE_NAME,
            reflection.SERVICE_NAME,
        )
        reflection.enable_server_reflection(reflection_names, server)

    bound_port = server.add_insecure_port(f"[::]:{port}")
    server._health_servicer = health_servicer
    return server, bound_port


async def mark_serving(server: grpc.aio.Server) -> None:
    health_servicer = getattr(server, "_health_servicer", None)
    if health_servicer is not None:
        await health_servicer.set("", health_pb2.HealthCheckResponse.SERVING)
        for name in SERVICE_NAMES:
            await health_servicer.set(name, health_pb2.HealthCheckResponse.SERVING)


async def mark_not_serving(server: grpc.aio.Server) -> None:
    health_servicer = getattr(server, "_health_servicer", None)
    if health_servicer is not None:
        await health_servicer.set("", health_pb2.HealthCheckResponse.NOT_SERVING)
        for name in SERVICE_NAMES:
            await health_servicer.set(name, health_pb2.HealthCheckResponse.NOT_SERVING)
