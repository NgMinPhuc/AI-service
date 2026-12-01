"""End-to-end tests for gRPC auth interceptor, RBAC, health check, and JSON logging."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import grpc
import jwt
import pytest
from ai import (
    admin_service_pb2,
    admin_service_pb2_grpc,
    knowledge_service_pb2,
    knowledge_service_pb2_grpc,
    session_service_pb2,
    session_service_pb2_grpc,
)
from cryptography.hazmat.primitives.asymmetric import rsa
from grpc_health.v1 import health_pb2, health_pb2_grpc
from jwt.algorithms import RSAAlgorithm

from ai_service.api.grpc.server import build_grpc_server, mark_serving
from ai_service.api.grpc.servicers import (
    AdminServiceServicer,
    KnowledgeServiceServicer,
    SessionServiceServicer,
)
from ai_service.infrastructure.auth import AuthServerInterceptor, JwtVerifier
from ai_service.infrastructure.logging import JsonFormatter
from ai_service.infrastructure.telemetry import OTelServerInterceptor


class _StaticJwksProvider:
    def __init__(self, jwk_dict: dict[str, str]) -> None:
        self._jwk = jwk_dict

    async def fetch_jwks(self) -> list[dict[str, str]]:
        return [self._jwk]


def _generate_rsa_keypair() -> tuple[Any, dict[str, str]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk["kid"] = "test-key-1"
    public_jwk["use"] = "sig"
    public_jwk["alg"] = "RS256"
    return private_key, public_jwk


def _mint_token(private_key: Any, *, sub: str, roles: list[str], token_type: str = "user") -> str:
    now = int(time.time())
    payload = {
        "sub": sub,
        "roles": roles,
        "type": token_type,
        "iat": now,
        "exp": now + 300,
    }
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": "test-key-1"})


@pytest.fixture
async def grpc_env() -> AsyncIterator[tuple[int, Any]]:
    private_key, jwk_dict = _generate_rsa_keypair()
    verifier = JwtVerifier(_StaticJwksProvider(jwk_dict))
    interceptors = [
        OTelServerInterceptor(),
        AuthServerInterceptor(verifier=verifier),
    ]
    server, port = build_grpc_server(
        session_servicer=SessionServiceServicer(),
        knowledge_servicer=KnowledgeServiceServicer(),
        admin_servicer=AdminServiceServicer(),
        port=0,
        interceptors=interceptors,
        enable_reflection=False,
    )
    await server.start()
    await mark_serving(server)
    try:
        yield port, private_key
    finally:
        await server.stop(grace=0)


async def test_health_check_public(grpc_env: tuple[int, Any]) -> None:
    port, _ = grpc_env
    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = health_pb2_grpc.HealthStub(channel)
        resp = await stub.Check(health_pb2.HealthCheckRequest(service=""))
        assert resp.status == health_pb2.HealthCheckResponse.SERVING


async def test_unauthenticated_rejected(grpc_env: tuple[int, Any]) -> None:
    port, _ = grpc_env
    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = admin_service_pb2_grpc.AdminServiceStub(channel)  # type: ignore[no-untyped-call]
        with pytest.raises(grpc.aio.AioRpcError) as exc_info:
            await stub.ListCards(admin_service_pb2.ListCardsRequest())
        assert exc_info.value.code() == grpc.StatusCode.UNAUTHENTICATED


async def test_admin_service_rbac(grpc_env: tuple[int, Any]) -> None:
    port, private_key = grpc_env
    candidate_tok = _mint_token(private_key, sub="u1", roles=["CANDIDATE"])
    service_tok = _mint_token(
        private_key, sub="interview-svc", roles=["SERVICE"], token_type="service"
    )
    admin_tok = _mint_token(private_key, sub="admin-1", roles=["ADMIN"])

    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = admin_service_pb2_grpc.AdminServiceStub(channel)  # type: ignore[no-untyped-call]

        with pytest.raises(grpc.aio.AioRpcError) as exc_cand:
            await stub.ListCards(
                admin_service_pb2.ListCardsRequest(),
                metadata=(("authorization", f"Bearer {candidate_tok}"),),
            )
        assert exc_cand.value.code() == grpc.StatusCode.PERMISSION_DENIED

        with pytest.raises(grpc.aio.AioRpcError) as exc_svc:
            await stub.ListCards(
                admin_service_pb2.ListCardsRequest(),
                metadata=(("authorization", f"Bearer {service_tok}"),),
            )
        assert exc_svc.value.code() == grpc.StatusCode.PERMISSION_DENIED

        # ADMIN passes auth and hits the UNIMPLEMENTED stub
        with pytest.raises(grpc.aio.AioRpcError) as exc_admin:
            await stub.ListCards(
                admin_service_pb2.ListCardsRequest(),
                metadata=(("authorization", f"Bearer {admin_tok}"),),
            )
        assert exc_admin.value.code() == grpc.StatusCode.UNIMPLEMENTED


async def test_session_service_requires_service_role(grpc_env: tuple[int, Any]) -> None:
    port, private_key = grpc_env
    candidate_tok = _mint_token(private_key, sub="u1", roles=["CANDIDATE"])
    service_tok = _mint_token(
        private_key, sub="interview-svc", roles=["SERVICE"], token_type="service"
    )

    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = session_service_pb2_grpc.SessionServiceStub(channel)  # type: ignore[no-untyped-call]

        with pytest.raises(grpc.aio.AioRpcError) as exc_cand:
            await stub.InitSession(
                session_service_pb2.InitSessionRequest(),
                metadata=(("authorization", f"Bearer {candidate_tok}"),),
            )
        assert exc_cand.value.code() == grpc.StatusCode.PERMISSION_DENIED

        with pytest.raises(grpc.aio.AioRpcError) as exc_svc:
            await stub.InitSession(
                session_service_pb2.InitSessionRequest(),
                metadata=(("authorization", f"Bearer {service_tok}"),),
            )
        assert exc_svc.value.code() == grpc.StatusCode.UNIMPLEMENTED


async def test_knowledge_service_allows_service_and_forwarded_user(
    grpc_env: tuple[int, Any],
) -> None:
    port, private_key = grpc_env
    candidate_tok = _mint_token(private_key, sub="u1", roles=["CANDIDATE"])
    service_tok = _mint_token(private_key, sub="cv-svc", roles=["SERVICE"], token_type="service")

    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = knowledge_service_pb2_grpc.KnowledgeServiceStub(channel)  # type: ignore[no-untyped-call]

        for tok in (candidate_tok, service_tok):
            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.EmbedTexts(
                    knowledge_service_pb2.EmbedTextsRequest(),
                    metadata=(("authorization", f"Bearer {tok}"),),
                )
            assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED


def test_json_formatter_redacts_user_text() -> None:
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="ai_service.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="turn_processed",
        args=(),
        exc_info=None,
    )
    record.answer_text = "secret candidate answer"
    record.latency_ms = 42
    output = json.loads(formatter.format(record))
    assert output["answer_text"] == "[REDACTED]"
    assert output["latency_ms"] == 42
