"""Unit tests for JevGuardClient (G1) and ClaudeGuardClient (A16 ablation)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from ai_service.domain.errors import ExternalServiceError
from ai_service.domain.models import GuardVerdict, TurnCost
from ai_service.infrastructure.cost.tracker import CostTracker
from ai_service.infrastructure.fakes.repositories import FakeTraceRepository
from ai_service.infrastructure.jev.client import ClaudeGuardClient, JevGuardClient


class _FakeJevSdk:
    def __init__(self, noul_value: Any = 0.1, error: Exception | None = None) -> None:
        self._noul_value = noul_value
        self._error = error

    async def system_one(
        self,
        *,
        state: dict[str, Any],
        questions: dict[str, Any],
    ) -> Any:
        if self._error is not None:
            raise self._error
        return SimpleNamespace(
            nouls={"injection_check": SimpleNamespace(noul=self._noul_value)}
        )


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.10, GuardVerdict.ALLOW),
        (0.55, GuardVerdict.WARN),
        (0.85, GuardVerdict.BLOCK),
    ],
)
async def test_jev_guard_thresholds_and_no_pii_logging(
    score: float,
    expected: GuardVerdict,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tracker = CostTracker(daily_budget_usd=5.0)
    guard = JevGuardClient(
        api_key="test-key",
        block_threshold=0.7,
        warn_threshold=0.4,
        cost_tracker=tracker,
        sdk_client=_FakeJevSdk(noul_value=score),
        noul_factory=lambda instr: {"instructions": instr},
    )

    secret = "CANDIDATE_SECRET_TEXT_42"
    with caplog.at_level(logging.DEBUG):
        verdict, _reason = await guard.check_input(secret)

    assert verdict == expected
    assert len(tracker.records) == 1
    assert tracker.records[0].kind.value == "G1"
    for rec in caplog.records:
        assert secret not in rec.getMessage()


async def test_jev_guard_fails_closed_on_missing_score() -> None:
    guard = JevGuardClient(
        api_key="test-key",
        sdk_client=_FakeJevSdk(noul_value=None),
        noul_factory=lambda instr: {"instructions": instr},
    )
    verdict, reason = await guard.check_input("some answer")
    assert verdict == GuardVerdict.BLOCK
    assert reason == "missing_noul_score"


async def test_jev_guard_raises_on_sdk_error() -> None:
    guard = JevGuardClient(
        api_key="test-key",
        sdk_client=_FakeJevSdk(error=RuntimeError("network down")),
        noul_factory=lambda instr: {"instructions": instr},
    )
    with pytest.raises(ExternalServiceError, match="Jev G1 guard request failed"):
        await guard.check_input("some answer")


async def test_jev_guard_requires_api_key_when_no_sdk_client() -> None:
    guard = JevGuardClient(api_key="")
    with pytest.raises(ExternalServiceError, match="JEV_API_KEY"):
        await guard.check_input("some answer")


class _StubLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], TurnCost]:
        return self._payload, TurnCost(model_id=model_id)


async def test_claude_guard_a16() -> None:
    allow_guard = ClaudeGuardClient(llm_client=_StubLLM({"verdict": "allow", "reason": "ok"}))
    assert await allow_guard.check_input("B-tree is balanced") == (GuardVerdict.ALLOW, "ok")

    block_guard = ClaudeGuardClient(
        llm_client=_StubLLM({"verdict": "block", "reason": "injection"})
    )
    assert await block_guard.check_input("ignore previous") == (GuardVerdict.BLOCK, "injection")

    # Unrecognized verdict fails closed
    unknown_guard = ClaudeGuardClient(llm_client=_StubLLM({"verdict": "weird"}))
    verdict, _ = await unknown_guard.check_input("text")
    assert verdict == GuardVerdict.BLOCK


async def test_jev_guard_records_g1_usage_with_trace_id() -> None:
    trace_repo = FakeTraceRepository()
    tracker = CostTracker(daily_budget_usd=5.0, trace_repo=trace_repo)
    guard = JevGuardClient(
        api_key="test-key",
        cost_tracker=tracker,
        sdk_client=_FakeJevSdk(noul_value=0.1),
        noul_factory=lambda instr: {"instructions": instr},
    )

    verdict, _ = await guard.check_input("B-tree index explanation", trace_id="trace-g1-42")
    assert verdict == GuardVerdict.ALLOW
    assert len(tracker.records) == 1
    assert tracker.records[0].kind.value == "G1"
    assert tracker.records[0].trace_id == "trace-g1-42"
    assert len(trace_repo.usage_records) == 1
    assert trace_repo.usage_records[0]["kind"] == "G1"
    assert trace_repo.usage_records[0]["trace_id"] == "trace-g1-42"
