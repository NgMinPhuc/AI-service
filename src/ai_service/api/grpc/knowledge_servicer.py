"""gRPC servicer implementation for ai.KnowledgeService (EmbedTexts, GetSkillChunks)."""

from __future__ import annotations

import grpc
from ai import knowledge_service_pb2, knowledge_service_pb2_grpc
from common import common_pb2

from ai_service.application.knowledge.service import KnowledgeService
from ai_service.domain.errors import (
    ExternalServiceError,
    PermissionDeniedError,
    UnauthenticatedError,
    ValidationError,
)


class KnowledgeServiceServicer(knowledge_service_pb2_grpc.KnowledgeServiceServicer):
    """Implements ai.KnowledgeService backed by KnowledgeService application service."""

    def __init__(self, service: KnowledgeService) -> None:
        self._service = service

    async def EmbedTexts(
        self,
        request: knowledge_service_pb2.EmbedTextsRequest,
        context: grpc.aio.ServicerContext,
    ) -> knowledge_service_pb2.EmbedTextsResponse:
        try:
            result = await self._service.embed_texts(list(request.texts))
        except ValidationError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except UnauthenticatedError as exc:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, str(exc))
        except PermissionDeniedError as exc:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        except ExternalServiceError as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))

        return knowledge_service_pb2.EmbedTextsResponse(
            embeddings=[
                knowledge_service_pb2.EmbeddingVector(values=vec)
                for vec in result.embeddings
            ],
            model_id=result.model_id,
            dimension=result.dimension,
        )

    async def GetSkillChunks(
        self,
        request: knowledge_service_pb2.GetSkillChunksRequest,
        context: grpc.aio.ServicerContext,
    ) -> knowledge_service_pb2.GetSkillChunksResponse:
        try:
            grouped = await self._service.get_skill_chunks(
                list(request.skill_ids),
                limit_per_skill=request.limit_per_skill,
            )
        except ValidationError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except UnauthenticatedError as exc:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, str(exc))
        except PermissionDeniedError as exc:
            await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(exc))
        except ExternalServiceError as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))

        results = [
            knowledge_service_pb2.SkillChunks(
                skill_id=skill_id,
                chunks=[
                    common_pb2.ChunkRef(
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
                    for chunk in chunks
                ],
            )
            for skill_id, chunks in grouped.items()
        ]
        return knowledge_service_pb2.GetSkillChunksResponse(results=results)
