"""End-to-end gRPC tests for AdminServiceServicer + AuthServerInterceptor RBAC."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import grpc
import jwt
import pytest
from ai import admin_service_pb2, admin_service_pb2_grpc
from common import common_pb2
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from ai_service.api.grpc.admin_servicer import AdminServiceServicer
from ai_service.api.grpc.server import build_grpc_server, mark_serving
from ai_service.api.grpc.servicers import KnowledgeServiceServicer, SessionServiceServicer
from ai_service.application.admin import AdminService
from ai_service.application.knowledge.skill_mapper import SkillMapper
from ai_service.domain.models import Card, CardKind, Nugget, NuggetImportance
from ai_service.infrastructure.auth import AuthServerInterceptor, JwtVerifier
from ai_service.infrastructure.chunking import MarkdownDocumentChunker
from ai_service.infrastructure.fakes.models import FakeEmbedder
from ai_service.infrastructure.fakes.repositories import (
    FakeCardBank,
    FakeJobRepository,
    FakeKbRepository,
)
from ai_service.infrastructure.jobs import InProcessJobRunner


class _StaticJwksProvider:
    def __init__(self, jwk_dict: dict[str, str]) -> None:
        self._jwk = jwk_dict

    async def fetch_jwks(self) -> list[dict[str, str]]:
        return [self._jwk]


def _generate_rsa_keypair() -> tuple[Any, dict[str, str]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk["kid"] = "admin-test-key"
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
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": "admin-test-key"})


@pytest.fixture
async def admin_grpc_env() -> AsyncIterator[tuple[int, Any, FakeCardBank, InProcessJobRunner]]:
    private_key, jwk_dict = _generate_rsa_keypair()
    verifier = JwtVerifier(_StaticJwksProvider(jwk_dict))

    card_bank = FakeCardBank()
    job_repo = FakeJobRepository()
    runner = InProcessJobRunner(job_repo=job_repo)
    admin_service = AdminService(
        kb_repo=FakeKbRepository(),
        card_bank=card_bank,
        job_repo=job_repo,
        embedder=FakeEmbedder(dimension=8),
        chunker=MarkdownDocumentChunker(),
        skill_mapper=SkillMapper(canonical_ids={"postgresql", "python"}),
        job_dispatcher=runner,
    )

    server, port = build_grpc_server(
        session_servicer=SessionServiceServicer(),
        knowledge_servicer=KnowledgeServiceServicer(),
        admin_servicer=AdminServiceServicer(admin_service),
        port=0,
        interceptors=[AuthServerInterceptor(verifier=verifier)],
        enable_reflection=False,
    )
    await server.start()
    await mark_serving(server)
    try:
        yield port, private_key, card_bank, runner
    finally:
        await runner.drain()
        await server.stop(grace=0)


async def test_admin_rbac_rejects_candidate_and_service(
    admin_grpc_env: tuple[int, Any, FakeCardBank, InProcessJobRunner],
) -> None:
    port, private_key, _, _ = admin_grpc_env
    candidate_tok = _mint_token(private_key, sub="cand-1", roles=["CANDIDATE"])
    service_tok = _mint_token(private_key, sub="svc-1", roles=["SERVICE"], token_type="service")

    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = admin_service_pb2_grpc.AdminServiceStub(channel)  # type: ignore[no-untyped-call]

        with pytest.raises(grpc.aio.AioRpcError) as exc_unauth:
            await stub.ListCards(admin_service_pb2.ListCardsRequest())
        assert exc_unauth.value.code() == grpc.StatusCode.UNAUTHENTICATED

        for tok in (candidate_tok, service_tok):
            with pytest.raises(grpc.aio.AioRpcError) as exc_denied:
                await stub.ListCards(
                    admin_service_pb2.ListCardsRequest(),
                    metadata=(("authorization", f"Bearer {tok}"),),
                )
            assert exc_denied.value.code() == grpc.StatusCode.PERMISSION_DENIED


async def test_admin_ingest_get_job_list_and_reject_e2e(
    admin_grpc_env: tuple[int, Any, FakeCardBank, InProcessJobRunner],
) -> None:
    port, private_key, card_bank, runner = admin_grpc_env
    admin_tok = _mint_token(private_key, sub="admin-1", roles=["ADMIN"])
    meta = (("authorization", f"Bearer {admin_tok}"),)

    cid = str(uuid.uuid4())
    await card_bank.save_card(
        Card(
            card_id=cid,
            skill_ids=("postgresql",),
            kind=CardKind.MAIN,
            question_text="What is WAL?",
            difficulty=2,
            nuggets=(
                Nugget(
                    nugget_id="n1",
                    card_id=cid,
                    text="Write-Ahead Logging ensures durability.",
                    importance=NuggetImportance.CORE,
                    chunk_ids=("ch1",),
                    verified=True,
                ),
            ),
        )
    )

    async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
        stub = admin_service_pb2_grpc.AdminServiceStub(channel)  # type: ignore[no-untyped-call]

        # Bad license -> INVALID_ARGUMENT
        with pytest.raises(grpc.aio.AioRpcError) as exc_lic:
            await stub.IngestDocuments(
                admin_service_pb2.IngestDocumentsRequest(
                    documents=[
                        admin_service_pb2.DocumentInput(
                            document_id="bad-1",
                            title="Bad License Doc",
                            content_markdown="# Hello\n\nSome content.",
                            license="CC-BY-NC-4.0",
                        )
                    ]
                ),
                metadata=meta,
            )
        assert exc_lic.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        # Good ingest -> returns job_id immediately
        ing_resp = await stub.IngestDocuments(
            admin_service_pb2.IngestDocumentsRequest(
                documents=[
                    admin_service_pb2.DocumentInput(
                        document_id="doc-pg",
                        title="Postgres WAL",
                        content_markdown=(
                            "# WAL\n\nPostgreSQL Write-Ahead Logging ensures crash recovery."
                        ),
                        license="MIT",
                        hint_skill_ids=["postgresql"],
                    )
                ]
            ),
            metadata=meta,
        )
        assert ing_resp.documents_accepted == 1
        assert ing_resp.job_id.startswith("ingest_")
        await runner.wait_for_job(ing_resp.job_id)

        # GetBuildJob
        job_resp = await stub.GetBuildJob(
            admin_service_pb2.GetBuildJobRequest(job_id=ing_resp.job_id),
            metadata=meta,
        )
        assert job_resp.status == admin_service_pb2.BUILD_JOB_STATUS_COMPLETED
        assert job_resp.processed_items == 1

        # ListCards
        list_resp = await stub.ListCards(
            admin_service_pb2.ListCardsRequest(
                page=common_pb2.PageRequest(page_size=10),
                skill_id="postgresql",
            ),
            metadata=meta,
        )
        assert len(list_resp.cards) == 1
        assert list_resp.cards[0].card_id == cid
        assert len(list_resp.cards[0].nuggets) == 1

        # RejectCard (idempotent)
        rej1 = await stub.RejectCard(
            admin_service_pb2.RejectCardRequest(card_id=cid, reason="Duplicate"),
            metadata=meta,
        )
        rej2 = await stub.RejectCard(
            admin_service_pb2.RejectCardRequest(card_id=cid, reason="Duplicate again"),
            metadata=meta,
        )
        assert rej1.card_id == cid
        assert rej1.rejected_at.seconds == rej2.rejected_at.seconds
