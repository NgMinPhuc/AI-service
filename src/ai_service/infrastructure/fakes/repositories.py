"""In-memory deterministic fakes for repository domain ports."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from ai_service.domain.errors import NotFoundError
from ai_service.domain.models import (
    BuildJob,
    BuildJobItem,
    Card,
    CardKind,
    Chunk,
    Document,
    ParentChunk,
    TurnCost,
    TurnTrace,
)


class FakeCardBank:
    """In-memory CardBank repository."""

    def __init__(self) -> None:
        self._cards: dict[str, Card] = {}

    async def save_card(self, card: Card) -> None:
        self._cards[card.card_id] = card

    async def get_card(self, card_id: str) -> Card | None:
        return self._cards.get(card_id)

    async def list_cards(
        self,
        *,
        skill_id: str | None = None,
        kind: CardKind | None = None,
        include_rejected: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Card], int]:
        filtered = [
            card
            for card in self._cards.values()
            if (include_rejected or not card.is_rejected)
            and (skill_id is None or skill_id in card.skill_ids)
            and (kind is None or card.kind == kind)
        ]
        filtered.sort(key=lambda c: c.card_id)
        total = len(filtered)
        return filtered[offset : offset + limit], total

    async def reject_card(self, card_id: str, reason: str) -> Card:
        card = self._cards.get(card_id)
        if card is None:
            raise NotFoundError(f"Card {card_id!r} not found")
        updated = replace(
            card,
            rejected_at=datetime.now(UTC),
            rejected_reason=reason,
        )
        self._cards[card_id] = updated
        return updated


class FakeKbRepository:
    """In-memory KbRepository."""

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._parents: dict[str, ParentChunk] = {}
        self._chunks: dict[str, Chunk] = {}

    async def upsert_document(self, document: Document) -> None:
        self._documents[document.document_id] = document

    async def save_parent_chunks(self, parents: list[ParentChunk]) -> None:
        for parent in parents:
            self._parents[parent.parent_id] = parent

    async def save_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

    async def get_skill_chunks(
        self,
        skill_ids: list[str],
        *,
        limit_per_skill: int = 5,
    ) -> dict[str, list[Chunk]]:
        result: dict[str, list[Chunk]] = {}
        ordered_chunks = sorted(self._chunks.values(), key=lambda c: c.chunk_id)
        for skill_id in skill_ids:
            matches = [c for c in ordered_chunks if skill_id in c.skills]
            result[skill_id] = matches[:limit_per_skill]
        return result


class FakeJobRepository:
    """In-memory JobRepository."""

    def __init__(self) -> None:
        self._jobs: dict[str, BuildJob] = {}
        self._items: dict[str, dict[str, BuildJobItem]] = {}

    async def create_job(self, job: BuildJob) -> None:
        self._jobs[job.job_id] = job
        self._items.setdefault(job.job_id, {})

    async def update_job(self, job: BuildJob) -> None:
        self._jobs[job.job_id] = job

    async def get_job(self, job_id: str) -> BuildJob | None:
        return self._jobs.get(job_id)

    async def upsert_item(self, item: BuildJobItem) -> None:
        self._items.setdefault(item.job_id, {})[item.target_key] = item

    async def list_items(self, job_id: str) -> list[BuildJobItem]:
        items = list(self._items.get(job_id, {}).values())
        items.sort(key=lambda it: it.target_key)
        return items

    async def list_all_target_keys(self) -> set[str]:
        return {
            target_key
            for job_items in self._items.values()
            for target_key in job_items
        }


class FakeTraceRepository:
    """In-memory TraceRepository tracking turn traces and daily LLM cost."""

    def __init__(self) -> None:
        self.traces: list[TurnTrace] = []
        self.usage: list[tuple[str, TurnCost]] = []
        self.usage_records: list[dict[str, Any]] = []

    async def record_turn_trace(self, trace: TurnTrace) -> None:
        self.traces.append(trace)

    async def record_llm_usage(
        self,
        *,
        model_id: str,
        cost: TurnCost,
        kind: str = "L1",
        latency_ms: int | None = None,
        job_id: str | None = None,
        trace_id: str | None = None,
        call_id: str = "",
    ) -> None:
        self.usage.append((model_id, cost))
        self.usage_records.append(
            {
                "call_id": call_id,
                "kind": kind,
                "model_id": model_id,
                "prompt_tokens": int(cost.prompt_tokens),
                "completion_tokens": int(cost.completion_tokens),
                "estimated_cost_usd": float(cost.estimated_cost_usd),
                "latency_ms": int(cost.latency_ms) if latency_ms is None else int(latency_ms),
                "job_id": job_id,
                "trace_id": trace_id,
            }
        )

    async def get_today_cost_usd(self) -> float:
        return sum(cost.estimated_cost_usd for _, cost in self.usage)
