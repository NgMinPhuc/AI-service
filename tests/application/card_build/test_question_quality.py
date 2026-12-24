"""Focused tests for D7/D8: English + interviewee-addressed question quality check."""

from __future__ import annotations

import pytest

from ai_service.application.card_build.nodes import (
    check_question_quality,
    route_after_verify,
)
from ai_service.application.card_build.prompts import L2_DRAFT_SYSTEM_PROMPT
from ai_service.application.card_build.state import CardBuildState, VerifiedNuggetPayload


@pytest.mark.parametrize(
    "question",
    [
        "How does a candidate key differ from a primary key in a relational database?",
        "What is the purpose of a release candidate in a deployment pipeline?",
        "How do you structure source code in a multi-package repository?",
        "Why is API documentation important when maintaining microservices?",
        "How would you debug a memory leak in a long-running Python worker?",
    ],
)
def test_check_question_quality_allows_valid_technical_questions(question: str) -> None:
    assert check_question_quality(question) is None


@pytest.mark.parametrize(
    ("question", "expected_reason"),
    [
        ("如何设计一个高可用的分布式缓存系统？", "non_english_question"),
        (
            "If a candidate says they used Redis, what follow-up should you ask?",
            "meta_interview_or_source_reference",
        ),
        (
            "If the candidate overlooks namespace isolation, what does that indicate?",
            "meta_interview_or_source_reference",
        ),
        (
            "Create a question that leads them through debugging a deadlock.",
            "meta_interview_or_source_reference",
        ),
        (
            "Based on the provided source, how does Raft elect a leader?",
            "meta_interview_or_source_reference",
        ),
        (
            "According to the provided documentation, what is the default timeout?",
            "meta_interview_or_source_reference",
        ),
        (
            "Which of the source chunks explains connection pooling?",
            "meta_interview_or_source_reference",
        ),
    ],
)
def test_check_question_quality_rejects_non_english_and_meta_questions(
    question: str, expected_reason: str
) -> None:
    assert check_question_quality(question) == expected_reason


def test_l2_prompt_states_english_and_second_person_requirement() -> None:
    lower = L2_DRAFT_SYSTEM_PROMPT.lower()
    assert "english" in lower
    assert "second person" in lower or "you" in lower
    assert "provided source" in lower


def test_route_after_verify_revises_then_drops_flagged_main_question() -> None:
    supported_nuggets = [
        VerifiedNuggetPayload(
            text=f"Nugget {i}",
            importance="core",
            chunk_ids=["c1"],
            probe_question="Can you explain further?",
            diagnose_question="What happens if it fails?",
            verdict="supported",
            term_overlap_ok=True,
            probe_verified=True,
            diagnose_verified=True,
            reason="",
        )
        for i in range(3)
    ]
    state_first: CardBuildState = {
        "skill_id": "sql",
        "heading_path": "Keys",
        "verified_nuggets": supported_nuggets,
        "revision_count": 0,
        "raw_metadata": {"question_flagged": True, "question_issue": "non_english_question"},
    }
    assert route_after_verify(state_first, max_revisions=1, min_nuggets=3) == "revise_from_chunks"

    state_exhausted: CardBuildState = {
        **state_first,
        "revision_count": 1,
    }
    assert route_after_verify(state_exhausted, max_revisions=1, min_nuggets=3) == "drop"


def test_leader_election_candidate_is_a_technical_term() -> None:
    assert check_question_quality("In Raft, when does a node become a candidate?") is None
    assert check_question_quality("How would a candidate explain an index?") is not None
