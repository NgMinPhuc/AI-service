"""Application service for KnowledgeService RPCs (EmbedTexts, GetSkillChunks)."""

from __future__ import annotations

from dataclasses import dataclass

from ai_service.domain.errors import ValidationError
from ai_service.domain.models import Chunk
from ai_service.domain.ports import Embedder, KbRepository

DEFAULT_MAX_EMBED_TEXTS = 128
DEFAULT_MAX_TEXT_CHARS = 8192
DEFAULT_LIMIT_PER_SKILL = 5
MAX_LIMIT_PER_SKILL = 20
MAX_SKILL_IDS = 50


@dataclass(frozen=True)
class EmbedTextsResult:
    embeddings: list[list[float]]
    model_id: str
    dimension: int


class KnowledgeService:
    """Coordinates EmbedTexts and GetSkillChunks with input validation and caps."""

    def __init__(
        self,
        *,
        embedder: Embedder,
        kb_repo: KbRepository,
        max_embed_texts: int = DEFAULT_MAX_EMBED_TEXTS,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        max_limit_per_skill: int = MAX_LIMIT_PER_SKILL,
    ) -> None:
        self._embedder = embedder
        self._kb_repo = kb_repo
        self._max_embed_texts = max_embed_texts
        self._max_text_chars = max_text_chars
        self._max_limit_per_skill = max_limit_per_skill

    async def embed_texts(self, texts: list[str]) -> EmbedTextsResult:
        if not texts:
            raise ValidationError("texts must not be empty")
        if len(texts) > self._max_embed_texts:
            raise ValidationError(
                f"Too many texts: {len(texts)} exceeds limit {self._max_embed_texts}"
            )

        cleaned: list[str] = []
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                raise ValidationError(f"texts[{idx}] must not be empty")
            if len(text) > self._max_text_chars:
                raise ValidationError(
                    f"texts[{idx}] length {len(text)} exceeds limit {self._max_text_chars}"
                )
            cleaned.append(text)

        vectors = await self._embedder.embed_texts(cleaned)
        return EmbedTextsResult(
            embeddings=vectors,
            model_id=self._embedder.model_id,
            dimension=self._embedder.dimension,
        )

    async def get_skill_chunks(
        self,
        skill_ids: list[str],
        *,
        limit_per_skill: int = DEFAULT_LIMIT_PER_SKILL,
    ) -> dict[str, list[Chunk]]:
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in skill_ids:
            sid = raw.strip().lower()
            if sid and sid not in seen:
                seen.add(sid)
                normalized.append(sid)

        if not normalized:
            raise ValidationError("skill_ids must not be empty")
        if len(normalized) > MAX_SKILL_IDS:
            raise ValidationError(
                f"Too many skill_ids: {len(normalized)} exceeds limit {MAX_SKILL_IDS}"
            )

        effective_limit = (
            DEFAULT_LIMIT_PER_SKILL
            if limit_per_skill <= 0
            else min(limit_per_skill, self._max_limit_per_skill)
        )
        return await self._kb_repo.get_skill_chunks(
            normalized,
            limit_per_skill=effective_limit,
        )
