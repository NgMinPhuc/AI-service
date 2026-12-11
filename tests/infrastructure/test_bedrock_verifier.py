"""Unit tests (boto3 Stubber) and opt-in live test for BedrockVerifierClient."""

from __future__ import annotations

import os
from typing import Any

import boto3
import pytest
from botocore.stub import Stubber

from ai_service.domain.errors import ExternalServiceError, ValidationError
from ai_service.domain.models import L3Verdict
from ai_service.infrastructure.bedrock.verifier import (
    BedrockVerifierClient,
    assert_non_claude_model,
)
from ai_service.infrastructure.cost.tracker import CostTracker


def _verify_response(verdict: str) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tu-v1",
                            "name": "emit_verification",
                            "input": {"verdict": verdict, "reason": "checked"},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 80, "outputTokens": 20, "totalTokens": 100},
        "metrics": {"latencyMs": 40},
    }


def test_rejects_claude_family_at_startup() -> None:
    with pytest.raises(ValidationError, match="Claude/Anthropic"):
        BedrockVerifierClient(model_id="anthropic.claude-haiku-5-5")

    with pytest.raises(ValidationError, match="Claude/Anthropic"):
        assert_non_claude_model("us.anthropic.claude-sonnet-4-6-v1:0")

    # Non-Claude models pass
    assert_non_claude_model("amazon.nova-pro-v1:0")
    assert_non_claude_model("meta.llama3-70b-instruct-v1:0")


@pytest.mark.parametrize(
    ("raw_verdict", "expected"),
    [
        ("supported", L3Verdict.SUPPORTED),
        ("unsupported", L3Verdict.UNSUPPORTED),
        ("contradicted", L3Verdict.CONTRADICTED),
        ("insufficient", L3Verdict.INSUFFICIENT),
    ],
)
async def test_verify_nugget_verdicts(raw_verdict: str, expected: L3Verdict) -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response("converse", _verify_response(raw_verdict))

    tracker = CostTracker(daily_budget_usd=5.0)
    verifier = BedrockVerifierClient(
        model_id="amazon.nova-pro-v1:0",
        boto_client=boto_client,
        cost_tracker=tracker,
    )

    with stubber:
        verdict, cost = await verifier.verify_nugget(
            nugget_text="Indexes speed up reads.",
            evidence_texts=["B-tree indexes speed up equality and range reads."],
        )

    assert verdict == expected
    assert cost.prompt_tokens == 80
    assert cost.model_id == "amazon.nova-pro-v1:0"
    assert len(tracker.records) == 1


async def test_verify_nugget_empty_evidence_returns_unsupported() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    verifier = BedrockVerifierClient(boto_client=boto_client)
    verdict, cost = await verifier.verify_nugget(nugget_text="Claim", evidence_texts=[])
    assert verdict == L3Verdict.UNSUPPORTED
    assert cost.prompt_tokens == 0


async def test_verify_nugget_invalid_verdict_raises() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response("converse", _verify_response("unknown_verdict"))

    verifier = BedrockVerifierClient(boto_client=boto_client)
    with stubber, pytest.raises(ExternalServiceError, match="invalid verdict"):
        await verifier.verify_nugget(nugget_text="Claim", evidence_texts=["Evidence"])


async def test_l3_verdict_exact_4_labels_rejects_partial() -> None:
    assert {v.value for v in L3Verdict} == {
        "supported",
        "unsupported",
        "contradicted",
        "insufficient",
    }
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response("converse", _verify_response("partial"))

    verifier = BedrockVerifierClient(boto_client=boto_client)
    with stubber, pytest.raises(ExternalServiceError, match="invalid verdict"):
        await verifier.verify_nugget(nugget_text="Claim", evidence_texts=["Evidence"])


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_BEDROCK") != "1",
    reason="Set RUN_LIVE_BEDROCK=1 with AWS credentials to run live Bedrock test",
)
async def test_live_verifier_nova_pro() -> None:
    verifier = BedrockVerifierClient(region_name=os.getenv("AWS_REGION", "ap-southeast-1"))
    verdict, cost = await verifier.verify_nugget(
        nugget_text="TCP uses a three-way handshake (SYN, SYN-ACK, ACK).",
        evidence_texts=["TCP establishes a connection using SYN, SYN-ACK, and ACK packets."],
    )
    assert verdict == L3Verdict.SUPPORTED
    assert cost.prompt_tokens > 0


@pytest.mark.asyncio
async def test_verifier_forwards_retry_backoff_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline card build passes longer backoff so Nova Pro throttling does not fail items."""
    import ai_service.infrastructure.bedrock.verifier as verifier_module

    captured: dict[str, Any] = {}

    async def _fake_retry(fn: Any, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        raise ExternalServiceError("stop after capture")

    monkeypatch.setattr(verifier_module, "run_with_deadline_retry", _fake_retry)
    verifier = BedrockVerifierClient(
        region_name="ap-southeast-2",
        boto_client=object(),
        max_attempts=8,
        max_delay_seconds=30.0,
    )

    with pytest.raises(ExternalServiceError):
        await verifier.verify_nugget(nugget_text="Claim", evidence_texts=["evidence"])

    assert captured["max_attempts"] == 8
    assert captured["max_delay_seconds"] == 30.0
