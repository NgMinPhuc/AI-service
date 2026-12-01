"""Tests for KnowledgeService application logic and gRPC KnowledgeServiceServicer + auth."""

from __future__ import annotations

import math

import grpc
import pytest
from ai import knowledge_service_pb2, knowledge_service_pb2_grpc

from ai_service.api.grpc.knowledge_servicer import KnowledgeServiceServicer
from ai_service.api.grpc.server import build_grpc_server
from ai_service.api.grpc.servicers import AdminServiceServicer, SessionServiceServicer
from ai_service.application.knowledge.service import KnowledgeService
from ai_service.domain.errors import ValidationError
from ai_service.domain.models import Chunk, Document, ParentChunk
from ai_service.infrastructure.embedding.qwen3_embedder import FakeEmbedder


class _FakeKbRepo:
    def __init__(self, chunks_by_skill: dict[str, list[Chunk]]) -> None:
        self._chunks_by_skill = chunks_by_skill
        self.last_limit: int = 0

    async def upsert_document(self, document: Document) -> None:
        pass

    async def save_parent_chunks(self, parents: list[ParentChunk]) -> None:
        pass

    async def save_chunks(self, chunks: list[Chunk]) -> None:
        pass

    async def get_skill_chunks(
        self,
        skill_ids: list[str],
        *,
        limit_per_skill: int = 5,
    ) -> dict[str, list[Chunk]]:
        self.last_limit = limit_per_skill
        return {
            sid: self._chunks_by_skill.get(sid, [])[:limit_per_skill]
            for sid in skill_ids
        }


async def test_knowledge_service_validation_and_caps() -> None:
    embedder = FakeEmbedder(dim=512)
    repo = _FakeKbRepo(
        {
            "python": [
                Chunk(
                    chunk_id=f"c{i}",
                    document_id="python",
                    parent_id=None,
                    index_text=f"Python chunk {i}",
                    heading_path="python > basics",
                    skills=("python",),
                    tier=1,
                )
                for i in range(25)
            ]
        }
    )
    svc = KnowledgeService(embedder=embedder, kb_repo=repo, max_embed_texts=2, max_text_chars=20)

    with pytest.raises(ValidationError, match="empty"):
        await svc.embed_texts([])

    with pytest.raises(ValidationError, match="Too many"):
        await svc.embed_texts(["a", "b", "c"])

    with pytest.raises(ValidationError, match="length"):
        await svc.embed_texts(["x" * 21])

    res = await svc.embed_texts(["hello world"])
    assert res.dimension == 512
    assert res.model_id == "fake-qwen3-d512"
    assert len(res.embeddings) == 1
    assert len(res.embeddings[0]) == 512
    norm = math.sqrt(sum(v * v for v in res.embeddings[0]))
    assert norm == pytest.approx(1.0, abs=1e-5)

    # limit_per_skill is capped at 20
    grouped = await svc.get_skill_chunks(["Python", "python"], limit_per_skill=100)
    assert repo.last_limit == 20
    assert len(grouped["python"]) == 20


async def test_knowledge_servicer_grpc_roundtrip() -> None:
    embedder = FakeEmbedder(dim=512)
    repo = _FakeKbRepo(
        {
            "python": [
                Chunk(
                    chunk_id="py-1",
                    document_id="python-docs",
                    parent_id="p-1",
                    index_text="python > gil\n\nThe GIL is a mutex.",
                    heading_path="python > gil",
                    skills=("python",),
                    tier=1,
                    license="PSF-2.0",
                    attribution="Python Software Foundation",
                )
            ]
        }
    )
    svc = KnowledgeService(embedder=embedder, kb_repo=repo)
    servicer = KnowledgeServiceServicer(svc)

    server, port = build_grpc_server(
        session_servicer=SessionServiceServicer(),
        knowledge_servicer=servicer,  # type: ignore[arg-type]
        admin_servicer=AdminServiceServicer(),
        port=0,
    )
    await server.start()
    try:
        async with grpc.aio.insecure_channel(f"localhost:{port}") as channel:
            stub = knowledge_service_pb2_grpc.KnowledgeServiceStub(channel)  # type: ignore[no-untyped-call]

            emb_resp = await stub.EmbedTexts(
                knowledge_service_pb2.EmbedTextsRequest(texts=["Python GIL", "PostgreSQL MVCC"])
            )
            assert emb_resp.model_id == "fake-qwen3-d512"
            assert emb_resp.dimension == 512
            assert len(emb_resp.embeddings) == 2
            assert len(emb_resp.embeddings[0].values) == 512

            chunks_resp = await stub.GetSkillChunks(
                knowledge_service_pb2.GetSkillChunksRequest(
                    skill_ids=["python"],
                    limit_per_skill=3,
                )
            )
            assert len(chunks_resp.results) == 1
            assert chunks_resp.results[0].skill_id == "python"
            assert chunks_resp.results[0].chunks[0].chunk_id == "py-1"
            assert chunks_resp.results[0].chunks[0].license == "PSF-2.0"

            with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                await stub.EmbedTexts(knowledge_service_pb2.EmbedTextsRequest(texts=[]))
            assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        await server.stop(grace=None)
