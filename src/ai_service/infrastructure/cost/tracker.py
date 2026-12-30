"""LLM/rerank usage accounting and daily + per-job cost ceiling enforcement."""

from __future__ import annotations

import inspect
import logging
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

from ai_service.domain.errors import BudgetExceededError
from ai_service.domain.models import TurnCost
from ai_service.domain.ports import TraceRepository

logger = logging.getLogger(__name__)


class UsageKind(StrEnum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L5 = "L5"
    L6 = "L6"
    G1 = "G1"
    RERANK = "rerank"


@dataclass(frozen=True)
class UsageRecord:
    kind: UsageKind
    model_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    job_id: str | None = None
    trace_id: str | None = None
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_turn_cost(self) -> TurnCost:
        return TurnCost(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            estimated_cost_usd=self.estimated_cost_usd,
            latency_ms=self.latency_ms,
            model_id=self.model_id,
        )


class CostTracker:
    """Enforces daily online USD ceiling and per-build-job USD ceiling."""

    def __init__(
        self,
        *,
        daily_budget_usd: float = 10.0,
        job_budget_usd: float | None = None,
        trace_repo: TraceRepository | None = None,
    ) -> None:
        self._daily_budget_usd = daily_budget_usd
        self._job_budget_usd = job_budget_usd
        self._trace_repo = trace_repo
        self._local_daily_cost_usd: float = 0.0
        self._job_costs: dict[str, float] = {}
        self._records: list[UsageRecord] = []

    @property
    def records(self) -> tuple[UsageRecord, ...]:
        return tuple(self._records)

    async def get_today_cost_usd(self) -> float:
        if self._trace_repo is not None:
            return await self._trace_repo.get_today_cost_usd()
        return self._local_daily_cost_usd

    def get_job_cost_usd(self, job_id: str) -> float:
        return self._job_costs.get(job_id, 0.0)

    async def check_budget(
        self,
        *,
        estimated_cost_usd: float = 0.0,
        job_id: str | None = None,
    ) -> None:
        """Raise BudgetExceededError if daily or per-job ceiling would be exceeded."""
        today_cost = await self.get_today_cost_usd()
        if today_cost + estimated_cost_usd > self._daily_budget_usd:
            raise BudgetExceededError(
                f"Daily LLM budget exceeded: current=${today_cost:.4f}, "
                f"ceiling=${self._daily_budget_usd:.4f}"
            )

        if job_id is not None and self._job_budget_usd is not None:
            job_cost = self.get_job_cost_usd(job_id)
            if job_cost + estimated_cost_usd > self._job_budget_usd:
                raise BudgetExceededError(
                    f"Build job {job_id!r} budget exceeded: current=${job_cost:.4f}, "
                    f"ceiling=${self._job_budget_usd:.4f}"
                )

    async def record(self, record: UsageRecord) -> None:
        """Record usage in memory and persist to TraceRepository when configured."""
        self._records.append(record)
        self._local_daily_cost_usd += record.estimated_cost_usd
        if record.job_id is not None:
            self._job_costs[record.job_id] = (
                self._job_costs.get(record.job_id, 0.0) + record.estimated_cost_usd
            )

        if self._trace_repo is not None:
            sig = inspect.signature(self._trace_repo.record_llm_usage)
            if "kind" in sig.parameters:
                await cast(Any, self._trace_repo).record_llm_usage(
                    model_id=record.model_id,
                    cost=record.to_turn_cost(),
                    kind=record.kind.value,
                    latency_ms=record.latency_ms,
                    job_id=record.job_id,
                    trace_id=record.trace_id,
                    call_id=record.call_id,
                )
            else:
                await self._trace_repo.record_llm_usage(
                    model_id=record.model_id,
                    cost=record.to_turn_cost(),
                )

        logger.info(
            "llm_usage_recorded",
            extra={
                "call_id": record.call_id,
                "kind": record.kind.value,
                "model_id": record.model_id,
                "prompt_tokens": record.prompt_tokens,
                "completion_tokens": record.completion_tokens,
                "estimated_cost_usd": round(record.estimated_cost_usd, 6),
                "latency_ms": record.latency_ms,
                "job_id": record.job_id or "",
                "trace_id": record.trace_id or "",
            },
        )
