"""Domain ports (Protocol interfaces, pure stdlib)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol

from ai_service.domain.models import (
    BuildJob,
    BuildJobItem,
    Card,
    CardKind,
    Chunk,
    Document,
    GuardVerdict,
    ParentChunk,
    ToolUseLoopResult,
    TurnCost,
    TurnTrace,
)


class Embedder(Protocol):
    """Computes dense L2-normalized embeddings for texts."""

    @property
    def model_id(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class Retriever(Protocol):
    """Hybrid BM25 + dense vector retriever over KB chunks."""

    async def search(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int = 8,
        query_vector: list[float] | None = None,
    ) -> list[Chunk]: ...


class Reranker(Protocol):
    """Cross-encoder / Bedrock reranker for candidate chunks."""

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        *,
        top_n: int = 5,
    ) -> list[Chunk]: ...


class LLMClient(Protocol):
    """Structured LLM client (L1 grading / L2 card generation / L5 report)."""

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        max_tokens: int = 1024,
        usage_kind: str = "L1",
        trace_id: str | None = None,
    ) -> tuple[dict[str, Any], TurnCost]: ...


ToolExecutor = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class ToolUseLLMClient(Protocol):
    """Multi-step tool-use LLM client with hard step ceiling (A17)."""

    async def converse_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        tools: Sequence[dict[str, Any]],
        final_tool_name: str,
        tool_executor: ToolExecutor,
        max_tool_calls: int = 3,
        max_tokens: int = 1024,
        deadline: float | None = None,
        trace_id: str | None = None,
    ) -> ToolUseLoopResult: ...


class VerifierClient(Protocol):
    """L3 verifier checking a drafted card's nuggets, probes, and diagnoses in one call."""

    async def verify_card(
        self,
        *,
        question: str,
        nuggets: Sequence[Mapping[str, Any]],
        evidence: Sequence[str],
    ) -> tuple[list[dict[str, Any]], TurnCost]: ...


class GuardClient(Protocol):
    """G1 input guard (code + Bedrock Guardrails)."""

    async def check_input(self, text: str) -> tuple[GuardVerdict, str]: ...


class CardBank(Protocol):
    """Repository for interview cards and their rubric nuggets."""

    async def save_card(self, card: Card) -> None: ...

    async def get_card(self, card_id: str) -> Card | None: ...

    async def list_cards(
        self,
        *,
        skill_id: str | None = None,
        kind: CardKind | None = None,
        include_rejected: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Card], int]: ...

    async def reject_card(self, card_id: str, reason: str) -> Card: ...


class KbRepository(Protocol):
    """Repository for KB documents, parent chunks, and indexed chunks."""

    async def upsert_document(self, document: Document) -> None: ...

    async def save_parent_chunks(self, parents: list[ParentChunk]) -> None: ...

    async def save_chunks(self, chunks: list[Chunk]) -> None: ...

    async def get_skill_chunks(
        self,
        skill_ids: list[str],
        *,
        limit_per_skill: int = 5,
    ) -> dict[str, list[Chunk]]: ...


class JobRepository(Protocol):
    """Repository for resumable offline build jobs and per-item checkpoints."""

    async def create_job(self, job: BuildJob) -> None: ...

    async def update_job(self, job: BuildJob) -> None: ...

    async def get_job(self, job_id: str) -> BuildJob | None: ...

    async def upsert_item(self, item: BuildJobItem) -> None: ...

    async def list_items(self, job_id: str) -> list[BuildJobItem]: ...

    async def list_all_target_keys(self) -> set[str]: ...


class TraceRepository(Protocol):
    """Repository for non-PII turn traces and daily LLM cost accounting."""

    async def record_turn_trace(self, trace: TurnTrace) -> None: ...

    async def record_llm_usage(self, *, model_id: str, cost: TurnCost) -> None: ...

    async def get_today_cost_usd(self) -> float: ...
