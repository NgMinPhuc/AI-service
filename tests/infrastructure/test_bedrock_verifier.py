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
    DEFAULT_VERIFIER_MODEL_ID,
    BedrockVerifierClient,
    assert_non_claude_model,
)
from ai_service.infrastructure.cost.tracker import CostTracker


def _verify_card_response(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tu-v1",
                            "name": "emit_card_verification",
                            "input": {"results": results},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 1000, "outputTokens": 500, "totalTokens": 1500},
        "metrics": {"latencyMs": 40},
    }


def _malformed_response() -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tu-bad",
                            "name": "emit_card_verification",
                            "input": {"results": "not-a-list"},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 100, "outputTokens": 20, "totalTokens": 120},
        "metrics": {"latencyMs": 10},
    }


def _sample_nuggets() -> list[dict[str, Any]]:
    return [
        {
            "text": "B-tree indexes speed up equality and range reads.",
            "probe_question": "When does a B-tree index help range queries?",
            "diagnose_question": "Why might a full table scan still occur?",
        },
        {
            "text": "Indexes add write overhead on INSERT and UPDATE.",
            "probe_question": "How do indexes affect write latency?",
            "diagnose_question": "What happens when a table has too many indexes?",
        },
    ]


def test_rejects_claude_family_at_startup() -> None:
    with pytest.raises(ValidationError, match="Claude/Anthropic"):
        BedrockVerifierClient(model_id="anthropic.claude-haiku-5-5")

    with pytest.raises(ValidationError, match="Claude/Anthropic"):
        assert_non_claude_model("us.anthropic.claude-sonnet-4-6-v1:0")

    # Non-Claude models pass (default is gpt-oss-120b)
    assert DEFAULT_VERIFIER_MODEL_ID == "openai.gpt-oss-120b-1:0"
    assert_non_claude_model("openai.gpt-oss-120b-1:0")
    assert_non_claude_model("meta.llama3-70b-instruct-v1:0")


async def test_verify_card_all_supported() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "supported",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "explicitly stated",
                },
                {
                    "verdict": "supported",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "explicitly stated",
                },
            ]
        ),
    )

    tracker = CostTracker(daily_budget_usd=5.0)
    verifier = BedrockVerifierClient(
        boto_client=boto_client,
        cost_tracker=tracker,
    )

    with stubber:
        results, cost = await verifier.verify_card(
            question="How do B-tree indexes work?",
            nuggets=_sample_nuggets(),
            evidence=[
                "B-tree indexes speed up equality and range reads "
                "but add write overhead on INSERT and UPDATE."
            ],
        )

    assert len(results) == 2
    assert all(r["verdict"] == L3Verdict.SUPPORTED for r in results)
    assert all(r["probe_ok"] and r["diagnose_ok"] for r in results)
    assert all(r["term_overlap_ok"] for r in results)
    assert cost.model_id == "openai.gpt-oss-120b-1:0"
    # 1000 in @ $0.15/1M (= 0.00015) + 500 out @ $0.62/1M (= 0.00031) = 0.00046
    assert cost.estimated_cost_usd == pytest.approx(0.00046, rel=1e-6)
    assert len(tracker.records) == 1


async def test_verify_card_one_contradicted() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "supported",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "matches chunk",
                },
                {
                    "verdict": "contradicted",
                    "probe_ok": False,
                    "diagnose_ok": True,
                    "reason": "chunk says writes are slower, not faster",
                },
            ]
        ),
    )

    verifier = BedrockVerifierClient(boto_client=boto_client)
    with stubber:
        results, _ = await verifier.verify_card(
            question="How do B-tree indexes work?",
            nuggets=_sample_nuggets(),
            evidence=["B-tree indexes speed up reads and slow down writes."],
        )

    assert results[0]["verdict"] == L3Verdict.SUPPORTED
    assert results[1]["verdict"] == L3Verdict.CONTRADICTED
    assert "slower" in results[1]["reason"]


async def test_verify_card_bad_probe_does_not_downgrade_nugget() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "supported",
                    "probe_ok": False,
                    "diagnose_ok": True,
                    "reason": "probe asks about hash indexes not in chunk",
                }
            ]
        ),
    )

    verifier = BedrockVerifierClient(boto_client=boto_client)
    with stubber:
        results, _ = await verifier.verify_card(
            question="How do B-tree indexes work?",
            nuggets=[_sample_nuggets()[0]],
            evidence=["B-tree indexes speed up equality and range reads."],
        )

    assert results[0]["verdict"] == L3Verdict.SUPPORTED
    assert results[0]["probe_ok"] is False
    assert results[0]["diagnose_ok"] is True


async def test_verify_card_no_keyword_overlap_still_supported() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "supported",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "paraphrase supported by evidence",
                }
            ]
        ),
    )

    verifier = BedrockVerifierClient(boto_client=boto_client)
    with stubber:
        results, _ = await verifier.verify_card(
            question="Explain caching.",
            nuggets=[
                {
                    "text": "Storing hot items in RAM lowers latency.",
                    "probe_question": "Why keep popular records in memory?",
                    "diagnose_question": "What happens on cache eviction?",
                }
            ],
            evidence=["Keeping frequently accessed entries in memory accelerates lookups."],
        )

    assert results[0]["term_overlap_ok"] is False
    assert results[0]["verdict"] == L3Verdict.SUPPORTED


async def test_verify_card_malformed_json_retries_then_succeeds() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response("converse", _malformed_response())
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "supported",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "ok on retry",
                }
            ]
        ),
    )

    verifier = BedrockVerifierClient(boto_client=boto_client, max_attempts=2)
    with stubber:
        results, cost = await verifier.verify_card(
            question="How do B-tree indexes work?",
            nuggets=[_sample_nuggets()[0]],
            evidence=["B-tree indexes speed up equality and range reads."],
        )

    assert len(results) == 1
    assert results[0]["verdict"] == L3Verdict.SUPPORTED
    assert cost.prompt_tokens == 1100


async def test_verify_card_empty_evidence_returns_unsupported() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    verifier = BedrockVerifierClient(boto_client=boto_client)
    results, cost = await verifier.verify_card(
        question="Q",
        nuggets=[{"text": "Claim", "probe_question": "", "diagnose_question": ""}],
        evidence=[],
    )
    assert len(results) == 1
    assert results[0]["verdict"] == L3Verdict.UNSUPPORTED
    assert cost.prompt_tokens == 0


async def test_verify_card_invalid_verdict_raises() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "unknown_verdict",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "",
                }
            ]
        ),
    )

    verifier = BedrockVerifierClient(boto_client=boto_client, max_attempts=1)
    with stubber, pytest.raises(ExternalServiceError, match="invalid"):
        await verifier.verify_card(
            question="Q",
            nuggets=[{"text": "Claim", "probe_question": "", "diagnose_question": ""}],
            evidence=["Evidence"],
        )


async def test_l3_verdict_exact_4_labels_rejects_partial() -> None:
    assert {v.value for v in L3Verdict} == {
        "supported",
        "unsupported",
        "contradicted",
        "insufficient",
    }
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _verify_card_response(
            [{"verdict": "partial", "probe_ok": True, "diagnose_ok": True, "reason": ""}]
        ),
    )

    verifier = BedrockVerifierClient(boto_client=boto_client, max_attempts=1)
    with stubber, pytest.raises(ExternalServiceError, match="invalid"):
        await verifier.verify_card(
            question="Q",
            nuggets=[{"text": "Claim", "probe_question": "", "diagnose_question": ""}],
            evidence=["Evidence"],
        )


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_BEDROCK") != "1",
    reason="Set RUN_LIVE_BEDROCK=1 with AWS credentials to run live Bedrock test",
)
async def test_live_verifier_gpt_oss() -> None:
    verifier = BedrockVerifierClient(region_name=os.getenv("AWS_REGION", "ap-southeast-2"))
    results, cost = await verifier.verify_card(
        question="How does TCP establish a connection?",
        nuggets=[
            {
                "text": "TCP uses a three-way handshake (SYN, SYN-ACK, ACK).",
                "probe_question": "What are the three packets in a TCP handshake?",
                "diagnose_question": "What happens if SYN-ACK is dropped?",
            }
        ],
        evidence=["TCP establishes a connection using SYN, SYN-ACK, and ACK packets."],
    )
    assert results[0]["verdict"] == L3Verdict.SUPPORTED
    assert cost.prompt_tokens > 0


@pytest.mark.asyncio
async def test_verifier_forwards_retry_backoff_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline card build passes longer backoff so Bedrock throttling does not fail items."""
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
        await verifier.verify_card(
            question="Q",
            nuggets=[{"text": "Claim", "probe_question": "", "diagnose_question": ""}],
            evidence=["evidence"],
        )

    assert captured["max_attempts"] == 8
    assert captured["max_delay_seconds"] == 30.0



async def test_verify_card_skips_reasoning_content_before_tool_use() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "reasoningContent": {
                                "reasoningText": {"text": "Thinking through the nugget..."}
                            }
                        },
                        {
                            "toolUse": {
                                "toolUseId": "tu-r1",
                                "name": "emit_card_verification",
                                "input": {
                                    "results": [
                                        {
                                            "verdict": "supported",
                                            "probe_ok": True,
                                            "diagnose_ok": True,
                                            "reason": "explicitly stated",
                                        }
                                    ]
                                },
                            }
                        },
                    ],
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 200, "outputTokens": 120, "totalTokens": 320},
            "metrics": {"latencyMs": 50},
        },
    )

    verifier = BedrockVerifierClient(boto_client=boto_client)
    with stubber:
        results, _ = await verifier.verify_card(
            question="How do B-tree indexes work?",
            nuggets=[_sample_nuggets()[0]],
            evidence=["B-tree indexes speed up equality and range reads."],
        )

    assert len(results) == 1
    assert results[0]["verdict"] == L3Verdict.SUPPORTED


async def test_verify_card_max_tokens_retries_once_with_doubled_limit() -> None:
    from botocore.stub import ANY

    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "reasoningContent": {
                                "reasoningText": {"text": "Truncated reasoning..."}
                            }
                        }
                    ],
                }
            },
            "stopReason": "max_tokens",
            "usage": {"inputTokens": 300, "outputTokens": 4096, "totalTokens": 4396},
            "metrics": {"latencyMs": 100},
        },
        expected_params={
            "modelId": DEFAULT_VERIFIER_MODEL_ID,
            "system": ANY,
            "messages": ANY,
            "toolConfig": ANY,
            "inferenceConfig": {"maxTokens": 4096},
        },
    )
    stubber.add_response(
        "converse",
        _verify_card_response(
            [
                {
                    "verdict": "supported",
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "succeeded with doubled maxTokens",
                }
            ]
        ),
        expected_params={
            "modelId": DEFAULT_VERIFIER_MODEL_ID,
            "system": ANY,
            "messages": ANY,
            "toolConfig": ANY,
            "inferenceConfig": {"maxTokens": 8192},
        },
    )

    verifier = BedrockVerifierClient(boto_client=boto_client, max_attempts=1)
    with stubber:
        results, cost = await verifier.verify_card(
            question="How do B-tree indexes work?",
            nuggets=[_sample_nuggets()[0]],
            evidence=["B-tree indexes speed up equality and range reads."],
        )

    assert len(results) == 1
    assert results[0]["verdict"] == L3Verdict.SUPPORTED
    assert cost.prompt_tokens == 1300
