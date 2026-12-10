"""Unit tests for pricing helpers and CostTracker budget enforcement."""

from __future__ import annotations

import pytest

from ai_service.domain.errors import BudgetExceededError
from ai_service.infrastructure.cost.pricing import (
    estimate_search_cost_usd,
    estimate_token_cost_usd,
)
from ai_service.infrastructure.cost.tracker import CostTracker, UsageKind, UsageRecord
from ai_service.infrastructure.fakes.repositories import FakeTraceRepository


def test_pricing_calculations() -> None:
    haiku_cost = estimate_token_cost_usd("anthropic.claude-haiku-5-5", 1000, 1000)
    assert haiku_cost == pytest.approx(0.0048)

    # Cross-region prefix resolves via suffix match
    prefixed_cost = estimate_token_cost_usd("apac.anthropic.claude-haiku-5-5", 1000, 1000)
    assert prefixed_cost == pytest.approx(haiku_cost)

    rerank_cost = estimate_search_cost_usd("cohere.rerank-v3-5:0", search_count=1)
    assert rerank_cost == pytest.approx(0.002)


async def test_daily_budget_ceiling_enforced() -> None:
    trace_repo = FakeTraceRepository()
    tracker = CostTracker(daily_budget_usd=0.05, trace_repo=trace_repo)

    await tracker.check_budget(estimated_cost_usd=0.04)
    await tracker.record(
        UsageRecord(
            kind=UsageKind.L1,
            model_id="anthropic.claude-haiku-5-5",
            prompt_tokens=1000,
            completion_tokens=500,
            estimated_cost_usd=0.04,
            latency_ms=120,
            trace_id="t-1",
        )
    )
    assert await tracker.get_today_cost_usd() == pytest.approx(0.04)

    with pytest.raises(BudgetExceededError, match="Daily LLM budget exceeded"):
        await tracker.check_budget(estimated_cost_usd=0.02)


async def test_per_job_budget_ceiling_enforced() -> None:
    tracker = CostTracker(daily_budget_usd=10.0, job_budget_usd=0.10)

    await tracker.record(
        UsageRecord(
            kind=UsageKind.L2,
            model_id="anthropic.claude-sonnet-4-6",
            prompt_tokens=2000,
            completion_tokens=1000,
            estimated_cost_usd=0.08,
            job_id="job-42",
        )
    )
    assert tracker.get_job_cost_usd("job-42") == pytest.approx(0.08)

    # Different job still has full budget
    await tracker.check_budget(estimated_cost_usd=0.05, job_id="job-99")

    # Same job exceeds ceiling
    with pytest.raises(BudgetExceededError, match="job-42"):
        await tracker.check_budget(estimated_cost_usd=0.03, job_id="job-42")


async def test_cost_tracker_persists_full_llm_usage_metadata() -> None:
    trace_repo = FakeTraceRepository()
    tracker = CostTracker(daily_budget_usd=5.0, trace_repo=trace_repo)

    rec = UsageRecord(
        kind=UsageKind.L2,
        model_id="anthropic.claude-sonnet-4-6",
        prompt_tokens=300,
        completion_tokens=150,
        estimated_cost_usd=0.012,
        latency_ms=420,
        job_id="job-7",
        trace_id="trace-9",
        call_id="call-abc",
    )
    await tracker.record(rec)

    assert len(trace_repo.usage_records) == 1
    saved = trace_repo.usage_records[0]
    assert saved["kind"] == "L2"
    assert saved["latency_ms"] == 420
    assert saved["job_id"] == "job-7"
    assert saved["trace_id"] == "trace-9"
    assert saved["call_id"] == "call-abc"
    assert saved["model_id"] == "anthropic.claude-sonnet-4-6"
