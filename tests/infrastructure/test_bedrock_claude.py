"""Unit tests (boto3 Stubber) and opt-in live test for BedrockClaudeClient."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import boto3
import pytest
from botocore.stub import Stubber

from ai_service.domain.errors import BudgetExceededError, ExternalServiceError
from ai_service.domain.models import CardKind, L1Label, NuggetImportance
from ai_service.infrastructure.bedrock.claude import (
    BedrockClaudeClient,
    DraftCardInput,
    GradeInput,
    GradeNuggetSpec,
    ReviseCardInput,
)
from ai_service.infrastructure.cost.tracker import CostTracker
from ai_service.infrastructure.fakes.repositories import FakeTraceRepository


def _converse_tool_response(tool_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tu-1",
                            "name": tool_name,
                            "input": payload,
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 120, "outputTokens": 45, "totalTokens": 165},
        "metrics": {"latencyMs": 50},
    }


async def test_grade_parses_schema_and_records_cost(caplog: pytest.LogCaptureFixture) -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_grade_result",
            {
                "nugget_grades": [
                    {"nugget_id": "n-1", "label": "covered", "quote": "uses B-tree index"},
                    {"nugget_id": "n-2", "label": "missing", "quote": ""},
                ],
                "summary": "Covered primary index concept.",
            },
        ),
    )

    trace_repo = FakeTraceRepository()
    tracker = CostTracker(daily_budget_usd=5.0, trace_repo=trace_repo)
    client = BedrockClaudeClient(boto_client=boto_client, cost_tracker=tracker)

    secret_user_answer = "UNIQUE_CANDIDATE_ANSWER_SECRET_999 uses B-tree index"
    with caplog.at_level(logging.DEBUG), stubber:
        result, cost = await client.grade(
            GradeInput(
                question_text="Explain Postgres indexing.",
                candidate_answer=secret_user_answer,
                nuggets=(
                    GradeNuggetSpec(nugget_id="n-1", text="B-tree index"),
                    GradeNuggetSpec(nugget_id="n-2", text="GIN index"),
                ),
            )
        )

    assert len(result.nugget_grades) == 2
    assert result.nugget_grades[0].label == L1Label.COVERED
    assert result.nugget_grades[1].label == L1Label.MISSING
    assert cost.prompt_tokens == 120
    assert cost.completion_tokens == 45
    assert cost.estimated_cost_usd > 0.0
    assert len(trace_repo.usage) == 1
    # Verify user answer text is never logged
    for rec in caplog.records:
        assert "UNIQUE_CANDIDATE_ANSWER_SECRET_999" not in rec.getMessage()


async def test_grade_retries_once_on_schema_error_then_succeeds() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    # First response: invalid label
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_grade_result",
            {"nugget_grades": [{"nugget_id": "n-1", "label": "invalid_label", "quote": ""}]},
        ),
    )
    # Second response: valid
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_grade_result",
            {"nugget_grades": [{"nugget_id": "n-1", "label": "partial", "quote": "partial"}]},
        ),
    )

    client = BedrockClaudeClient(boto_client=boto_client)
    with stubber:
        result, cost = await client.grade(
            GradeInput(
                question_text="Q",
                candidate_answer="A",
                nuggets=(GradeNuggetSpec(nugget_id="n-1", text="N"),),
            )
        )

    assert result.nugget_grades[0].label == L1Label.PARTIAL
    assert cost.prompt_tokens == 240  # summed across both attempts


async def test_grade_fails_clearly_after_second_schema_error() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    for _ in range(2):
        stubber.add_response(
            "converse",
            _converse_tool_response(
                "emit_grade_result",
                {"nugget_grades": [{"nugget_id": "", "label": "bogus", "quote": ""}]},
            ),
        )

    client = BedrockClaudeClient(boto_client=boto_client)
    with stubber, pytest.raises(ExternalServiceError, match="schema validation"):
        await client.grade(
            GradeInput(
                question_text="Q",
                candidate_answer="A",
                nuggets=(GradeNuggetSpec(nugget_id="n-1", text="N"),),
            )
        )


async def test_draft_and_revise_card() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_card_draft",
            {
                "question_text": "How does MVCC work in PostgreSQL?",
                "difficulty": 3,
                "nuggets": [
                    {
                        "text": "Each transaction sees a snapshot of tuples via xmin/xmax.",
                        "importance": NuggetImportance.CORE.value,
                        "chunk_ids": ["c-1"],
                    }
                ],
            },
        ),
    )
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_card_draft",
            {
                "question_text": "How does MVCC isolate readers from writers?",
                "difficulty": 3,
                "nuggets": [
                    {
                        "text": "Readers do not block writers because old tuple versions remain.",
                        "importance": NuggetImportance.CORE.value,
                        "chunk_ids": ["c-1"],
                    }
                ],
            },
        ),
    )

    client = BedrockClaudeClient(boto_client=boto_client)
    with stubber:
        draft, _ = await client.draft_card(
            DraftCardInput(
                skill_ids=("postgres.mvcc",),
                kind=CardKind.MAIN,
                difficulty=3,
                evidence_chunks=(("c-1", "PostgreSQL MVCC uses xmin/xmax tuple visibility."),),
            )
        )
        revised, _ = await client.revise_card(
            ReviseCardInput(
                previous_question=draft.question_text,
                previous_nuggets=(draft.nuggets[0].text,),
                verifier_feedback="Clarify reader/writer non-blocking behavior.",
                evidence_chunks=(("c-1", "Readers do not block writers in MVCC."),),
                skill_ids=("postgres.mvcc",),
                kind=CardKind.MAIN,
                difficulty=3,
            )
        )

    assert draft.difficulty == 3
    assert revised.nuggets[0].chunk_ids == ["c-1"]


async def test_throttling_retry_respects_deadline() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_client_error("converse", service_error_code="ThrottlingException")

    client = BedrockClaudeClient(boto_client=boto_client, max_attempts=3)
    # Deadline already almost expired -> should abort retry immediately without hanging
    tight_deadline = time.monotonic() + 0.05
    with stubber, pytest.raises(ExternalServiceError, match="deadline"):
        await client.generate_json(
            system_prompt="sys",
            user_prompt="usr",
            model_id="anthropic.claude-haiku-5-5",
            deadline=tight_deadline,
        )


async def test_budget_ceiling_blocks_call() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    tracker = CostTracker(daily_budget_usd=0.0)
    client = BedrockClaudeClient(boto_client=boto_client, cost_tracker=tracker)

    with pytest.raises(BudgetExceededError):
        await client.generate_json(
            system_prompt="sys",
            user_prompt="user prompt text",
            model_id="anthropic.claude-haiku-5-5",
        )


async def test_l1_label_exact_5_labels_and_rejects_legacy_names() -> None:
    assert {label.value for label in L1Label} == {
        "covered",
        "partial",
        "missing",
        "contradicted",
        "out_of_evidence",
    }
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    # Legacy "missed" fails schema validation; retry returns valid "out_of_evidence"
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_grade_result",
            {"nugget_grades": [{"nugget_id": "n-1", "label": "missed", "quote": ""}]},
        ),
    )
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_grade_result",
            {
                "nugget_grades": [
                    {"nugget_id": "n-1", "label": "out_of_evidence", "quote": "extra claim"}
                ]
            },
        ),
    )

    client = BedrockClaudeClient(boto_client=boto_client)
    with stubber:
        result, _ = await client.grade(
            GradeInput(
                question_text="Q",
                candidate_answer="extra claim",
                nuggets=(GradeNuggetSpec(nugget_id="n-1", text="N"),),
            )
        )
    assert result.nugget_grades[0].label == L1Label.OUT_OF_EVIDENCE


async def test_deepseek_model_omits_thinking_field() -> None:
    from botocore.stub import ANY

    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _converse_tool_response("emit_json", {"question_text": "Q", "nuggets": []}),
        expected_params={
            "modelId": "deepseek.v3.2",
            "system": ANY,
            "messages": ANY,
            "toolConfig": ANY,
            "inferenceConfig": {"maxTokens": 1024},
        },
    )
    client = BedrockClaudeClient(boto_client=boto_client, l2_model_id="deepseek.v3.2")
    with stubber:
        payload, cost = await client.generate_json(
            system_prompt="sys",
            user_prompt="usr",
            model_id="deepseek.v3.2",
        )
    assert payload["question_text"] == "Q"
    assert cost.model_id == "deepseek.v3.2"


async def test_claude_model_sends_thinking_disabled_field() -> None:
    from botocore.stub import ANY

    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "converse",
        _converse_tool_response("emit_json", {"ok": True}),
        expected_params={
            "modelId": "global.anthropic.claude-haiku-4-5-20251001-v1:0",
            "system": ANY,
            "messages": ANY,
            "toolConfig": ANY,
            "inferenceConfig": {"maxTokens": 1024},
            "additionalModelRequestFields": {"thinking": {"type": "disabled"}},
        },
    )
    client = BedrockClaudeClient(boto_client=boto_client)
    with stubber:
        payload, _ = await client.generate_json(
            system_prompt="sys",
            user_prompt="usr",
            model_id="global.anthropic.claude-haiku-4-5-20251001-v1:0",
        )
    assert payload["ok"] is True


async def test_deepseek_draft_card_retries_on_bad_schema() -> None:
    boto_client = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
    stubber = Stubber(boto_client)
    # First response: bad schema (missing required fields / empty nuggets)
    stubber.add_response(
        "converse",
        _converse_tool_response("emit_card_draft", {"question_text": "", "difficulty": 99}),
    )
    # Second response: valid CardDraft
    stubber.add_response(
        "converse",
        _converse_tool_response(
            "emit_card_draft",
            {
                "question_text": "How does MVCC work in PostgreSQL?",
                "difficulty": 3,
                "nuggets": [
                    {
                        "text": "Writers do not block readers.",
                        "importance": "core",
                        "chunk_ids": ["c1"],
                    }
                ],
            },
        ),
    )
    client = BedrockClaudeClient(boto_client=boto_client, l2_model_id="deepseek.v3.2")
    with stubber:
        draft, cost = await client.draft_card(
            DraftCardInput(
                skill_ids=("postgres",),
                kind=CardKind.MAIN,
                difficulty=3,
                evidence_chunks=(("c1", "Writers do not block readers in PostgreSQL MVCC."),),
            )
        )
    assert draft.question_text == "How does MVCC work in PostgreSQL?"
    assert cost.prompt_tokens == 240
    assert cost.model_id == "deepseek.v3.2"


def test_deepseek_v32_pricing_lookup() -> None:
    from ai_service.infrastructure.cost.pricing import estimate_token_cost_usd, resolve_price

    price = resolve_price("deepseek.v3.2")
    assert price.input_per_1k_usd == pytest.approx(0.00064)
    assert price.output_per_1k_usd == pytest.approx(0.00191)
    cost = estimate_token_cost_usd("deepseek.v3.2", 1000, 1000)
    assert cost == pytest.approx(0.00064 + 0.00191)


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_BEDROCK") != "1",
    reason="Set RUN_LIVE_BEDROCK=1 with AWS credentials to run live Bedrock test",
)
async def test_live_claude_grade() -> None:
    client = BedrockClaudeClient(region_name=os.getenv("AWS_REGION", "ap-southeast-1"))
    result, cost = await client.grade(
        GradeInput(
            question_text="What is HTTP 429?",
            candidate_answer="HTTP 429 means Too Many Requests for rate limiting.",
            nuggets=(GradeNuggetSpec(nugget_id="n-1", text="Too Many Requests / rate limit"),),
        )
    )
    assert len(result.nugget_grades) == 1
    assert cost.prompt_tokens > 0
