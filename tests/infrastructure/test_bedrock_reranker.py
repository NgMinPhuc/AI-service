"""Unit tests (boto3 Stubber) and opt-in live test for CohereReranker."""

from __future__ import annotations

import os

import boto3
import pytest
from botocore.stub import Stubber

from ai_service.domain.models import Chunk
from ai_service.infrastructure.bedrock.reranker import CohereReranker
from ai_service.infrastructure.cost.tracker import CostTracker


async def test_score_texts_preserves_input_order() -> None:
    boto_client = boto3.client("bedrock-agent-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "rerank",
        {
            "results": [
                {"index": 2, "relevanceScore": 0.92},
                {"index": 0, "relevanceScore": 0.41},
                {"index": 1, "relevanceScore": 0.15},
            ]
        },
    )

    tracker = CostTracker(daily_budget_usd=5.0)
    reranker = CohereReranker(boto_client=boto_client, cost_tracker=tracker)

    with stubber:
        scores = await reranker.score_texts("postgres index", ["doc0", "doc1", "doc2"])

    assert scores == [0.41, 0.15, 0.92]
    assert len(tracker.records) == 1
    assert tracker.records[0].kind.value == "rerank"


async def test_rerank_sorts_descending_and_slices_top_n() -> None:
    boto_client = boto3.client("bedrock-agent-runtime", region_name="ap-southeast-1")
    stubber = Stubber(boto_client)
    stubber.add_response(
        "rerank",
        {
            "results": [
                {"index": 1, "relevanceScore": 0.88},
                {"index": 0, "relevanceScore": 0.25},
                {"index": 2, "relevanceScore": 0.61},
            ]
        },
    )

    chunks = [
        Chunk(chunk_id="c-0", document_id="d-1", parent_id=None, index_text="a", heading_path=""),
        Chunk(chunk_id="c-1", document_id="d-1", parent_id=None, index_text="b", heading_path=""),
        Chunk(chunk_id="c-2", document_id="d-1", parent_id=None, index_text="c", heading_path=""),
    ]
    reranker = CohereReranker(boto_client=boto_client)

    with stubber:
        ranked = await reranker.rerank("query", chunks, top_n=2)

    assert [c.chunk_id for c in ranked] == ["c-1", "c-2"]
    assert [c.score for c in ranked] == [0.88, 0.61]


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_BEDROCK") != "1",
    reason="Set RUN_LIVE_BEDROCK=1 with AWS credentials to run live Bedrock test",
)
async def test_live_cohere_rerank() -> None:
    reranker = CohereReranker(region_name=os.getenv("AWS_REGION", "ap-southeast-1"))
    scores = await reranker.score_texts(
        "What is a B-tree index?",
        ["B-tree indexes organize keys in balanced trees.", "Bananas are yellow fruit."],
    )
    assert len(scores) == 2
    assert scores[0] > scores[1]
