"""Unit tests for BuildReport structured ReportRecord and 3-view narratives (Plan 039, ADR-0007)."""

from __future__ import annotations

from typing import Any

import pytest

from ai_service.application.session.proto_mapper import report_to_proto
from ai_service.application.session.report import build_report_record
from ai_service.domain.errors import ExternalServiceError
from ai_service.domain.models import (
    DEFAULT_REPORT_DISCLAIMER,
    NuggetImportance,
    TurnCost,
)
from ai_service.domain.policy import (
    BetaParams,
    CandidateProfile,
    JdSkill,
    NuggetEvidence,
    NuggetLabel,
    SessionState,
    SkillLevel,
    SkillState,
)
from ai_service.infrastructure.fakes.models import FakeLLMClient


class _RecordingLLMClient:
    """Fake Claude client that records prompts, call count, and returns scripted payloads."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], TurnCost]:
        idx = len(self.calls)
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "model_id": model_id,
                "max_tokens": max_tokens,
            }
        )
        payload = self._responses[min(idx, len(self._responses) - 1)]
        return payload, TurnCost(
            prompt_tokens=120,
            completion_tokens=60,
            estimated_cost_usd=0.0005,
            latency_ms=42,
            model_id=model_id,
        )


def _sample_state(
    *,
    raw_quote: str = "I deployed Postgres with WAL archiving on bare metal",
) -> SessionState:
    profile = CandidateProfile(
        cv_id="cv-1",
        jd_id="jd-1",
        target_level=SkillLevel.MID,
        cv_skill_ids=("postgresql", "docker"),
        jd_skills=(
            JdSkill(skill_id="postgresql", required_level=SkillLevel.MID, weight=0.6),
            JdSkill(skill_id="docker", required_level=SkillLevel.MID, weight=0.4),
        ),
        gap_skill_ids=("kubernetes",),
    )
    pg_state = SkillState(
        skill_id="postgresql",
        beta=BetaParams(alpha=8.0, beta=2.0),  # mean = 0.80 (strength)
        turns_asked=2,
        current_difficulty=3,
        evidences=(
            NuggetEvidence(
                skill_id="postgresql",
                nugget_id="n-1",
                nugget_text="WAL ensures durability before commit",
                importance=NuggetImportance.CORE,
                label=NuggetLabel.COVERED,
                quote=raw_quote,
                card_id="card-pg-1",
                chunk_ids=("chunk-pg-1",),
            ),
        ),
    )
    docker_state = SkillState(
        skill_id="docker",
        beta=BetaParams(alpha=2.0, beta=6.0),  # mean = 0.25 (CV contradiction)
        turns_asked=2,
        current_difficulty=2,
        evidences=(
            NuggetEvidence(
                skill_id="docker",
                nugget_id="n-2",
                nugget_text="Multi-stage builds reduce final image size",
                importance=NuggetImportance.CORE,
                label=NuggetLabel.CONTRADICTED,
                quote="Docker images are always single layer",
                card_id="card-dk-1",
                chunk_ids=("chunk-dk-1",),
            ),
        ),
    )
    return SessionState(
        schema_version=1,
        session_id="sess-039",
        profile=profile,
        skill_queue=("postgresql", "docker"),
        current_skill_index=2,
        out_of_kb_skill_ids=("kubernetes",),
        skill_states={"postgresql": pg_state, "docker": docker_state},
        total_turns=4,
        max_turns=15,
        session_finished=True,
    )


@pytest.mark.asyncio
async def test_build_report_record_single_llm_call_and_all_fields() -> None:
    raw_quote = "UNIQUE_CANDIDATE_ANSWER_QUOTE_42"
    state = _sample_state(raw_quote=raw_quote)
    llm = _RecordingLLMClient(
        [
            {
                "user_advice": "Focus on Docker multi-stage builds; keep reinforcing PostgreSQL.",
                "recruiter_summary": (
                    "Strong PostgreSQL (0.80), developing Docker (0.25); JD fit 0.58."
                ),
                "admin_notes": (
                    "4 turns completed; 1 out-of-KB skill (kubernetes); 1 CV contradiction."
                ),
            }
        ]
    )

    report, record, cost = await build_report_record(
        state,
        llm_client=llm,
        skill_names={"postgresql": "PostgreSQL", "docker": "Docker"},
    )

    # Exactly 1 Claude call per report (LLM_CALLS L5).
    assert len(llm.calls) == 1
    assert cost.prompt_tokens == 120
    assert cost.completion_tokens == 60

    # Deterministic policy fields + 3-view narratives populated.
    assert record.session_id == "sess-039"
    assert record.overall_score == pytest.approx(report.overall_score)
    assert record.jd_fit_score == pytest.approx(0.6 * 0.8 + 0.4 * 0.25)
    assert record.strengths == ("PostgreSQL",)
    assert len(record.cv_contradictions) == 1
    assert "Docker" in record.cv_contradictions[0]
    assert record.out_of_kb_skill_ids == ("kubernetes",)
    assert record.total_turns == 4
    assert record.user_advice.startswith("Focus on Docker")
    assert record.recruiter_summary.startswith("Strong PostgreSQL")
    assert record.admin_notes.startswith("4 turns completed")
    assert record.disclaimer == DEFAULT_REPORT_DISCLAIMER
    # Empty in workflow mode (plan 033 populates in agent mode).
    assert record.trace == ()

    # Raw candidate answer quotes must never be passed to prompt or appear in recruiter_summary.
    assert raw_quote not in llm.calls[0]["user_prompt"]
    assert raw_quote not in record.recruiter_summary
    assert "Docker images are always single layer" not in llm.calls[0]["user_prompt"]
    assert "Docker images are always single layer" not in record.recruiter_summary


@pytest.mark.asyncio
async def test_build_report_record_retries_once_on_schema_error() -> None:
    state = _sample_state()
    llm = _RecordingLLMClient(
        [
            {"user_advice": "missing other keys"},  # invalid schema
            {
                "user_advice": "Practice Docker fundamentals.",
                "recruiter_summary": "Solid PostgreSQL fundamentals; JD fit 0.58.",
                "admin_notes": "Completed in 4 turns with 1 CV contradiction.",
            },
        ]
    )

    _, record, cost = await build_report_record(state, llm_client=llm)

    assert len(llm.calls) == 2
    assert cost.prompt_tokens == 240
    assert record.user_advice == "Practice Docker fundamentals."
    assert record.recruiter_summary == "Solid PostgreSQL fundamentals; JD fit 0.58."
    assert record.admin_notes == "Completed in 4 turns with 1 CV contradiction."


@pytest.mark.asyncio
async def test_build_report_record_raises_after_retry_exhausted() -> None:
    state = _sample_state()
    llm = _RecordingLLMClient([{"bad": "payload"}, {"still": "bad"}])

    with pytest.raises(ExternalServiceError, match="schema validation"):
        await build_report_record(state, llm_client=llm)

    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_build_report_record_with_fake_llm_and_proto_mapper() -> None:
    state = _sample_state()
    report, record, _ = await build_report_record(
        state,
        llm_client=FakeLLMClient(),
        skill_names={"postgresql": "PostgreSQL", "docker": "Docker"},
    )

    pb = report_to_proto(
        report,
        skill_names={"postgresql": "PostgreSQL", "docker": "Docker", "kubernetes": "Kubernetes"},
        record=record,
    )

    assert pb.session_id == "sess-039"
    assert pb.HasField("record")
    assert pb.record.session_id == "sess-039"
    assert pb.record.jd_fit_score == pytest.approx(record.jd_fit_score)
    assert list(pb.record.strengths) == ["PostgreSQL"]
    assert len(pb.record.cv_contradictions) == 1
    assert pb.record.user_advice
    assert pb.record.recruiter_summary
    assert pb.record.admin_notes
    assert pb.record.disclaimer == DEFAULT_REPORT_DISCLAIMER
    assert list(pb.record.trace) == []


@pytest.mark.asyncio
async def test_build_report_record_zero_turns_makes_no_llm_call_and_returns_zero_score() -> None:
    profile = CandidateProfile(
        cv_id="cv-1",
        jd_id="jd-1",
        target_level=SkillLevel.MID,
        cv_skill_ids=("postgresql", "docker"),
        jd_skills=(
            JdSkill(skill_id="postgresql", required_level=SkillLevel.MID, weight=0.6),
            JdSkill(skill_id="docker", required_level=SkillLevel.MID, weight=0.4),
        ),
        gap_skill_ids=(),
    )
    state = SessionState(
        schema_version=1,
        session_id="sess-zero",
        profile=profile,
        skill_queue=("postgresql", "docker"),
        current_skill_index=0,
        out_of_kb_skill_ids=(),
        skill_states={
            "postgresql": SkillState(
                skill_id="postgresql",
                beta=BetaParams(alpha=4.0, beta=2.0),  # CV prior mean = 0.67
                turns_asked=0,
                current_difficulty=2,
            ),
            "docker": SkillState(
                skill_id="docker",
                beta=BetaParams(alpha=4.0, beta=2.0),
                turns_asked=0,
                current_difficulty=2,
            ),
        },
        total_turns=0,
        max_turns=15,
        session_finished=True,
    )
    llm = _RecordingLLMClient([{"user_advice": "x", "recruiter_summary": "y", "admin_notes": "z"}])

    report, record, cost = await build_report_record(state, llm_client=llm)

    assert llm.calls == []
    assert cost.prompt_tokens == 0
    assert cost.completion_tokens == 0
    assert report.overall_score == 0.0
    assert report.skill_reports == ()
    assert record.overall_score == 0.0
    assert record.jd_fit_score == 0.0
    assert record.strengths == ()
    assert record.cv_contradictions == ()
    assert "no interview questions were answered" in record.user_advice.lower()
    assert "no interview questions were answered" in record.recruiter_summary.lower()
    assert "0 answered turns" in record.admin_notes.lower()


@pytest.mark.asyncio
async def test_build_report_record_omits_unasked_skills_from_reports_and_average() -> None:
    profile = CandidateProfile(
        cv_id="cv-1",
        jd_id="jd-1",
        target_level=SkillLevel.MID,
        cv_skill_ids=("postgresql", "docker"),
        jd_skills=(
            JdSkill(skill_id="postgresql", required_level=SkillLevel.MID, weight=0.5),
            JdSkill(skill_id="docker", required_level=SkillLevel.MID, weight=0.5),
        ),
        gap_skill_ids=(),
    )
    state = SessionState(
        schema_version=1,
        session_id="sess-partial",
        profile=profile,
        skill_queue=("postgresql", "docker"),
        current_skill_index=1,
        out_of_kb_skill_ids=(),
        skill_states={
            "postgresql": SkillState(
                skill_id="postgresql",
                beta=BetaParams(alpha=8.0, beta=2.0),  # mean = 0.80
                turns_asked=2,
                current_difficulty=3,
            ),
            "docker": SkillState(
                skill_id="docker",
                beta=BetaParams(alpha=4.0, beta=2.0),  # unasked CV prior mean = 0.67
                turns_asked=0,
                current_difficulty=2,
            ),
        },
        total_turns=2,
        max_turns=15,
        session_finished=True,
    )
    llm = _RecordingLLMClient(
        [
            {
                "user_advice": "Keep practicing PostgreSQL.",
                "recruiter_summary": "Assessed PostgreSQL only (0.80).",
                "admin_notes": "2 turns completed.",
            }
        ]
    )

    report, record, _ = await build_report_record(state, llm_client=llm)

    assert len(llm.calls) == 1
    assert [sr.skill_id for sr in report.skill_reports] == ["postgresql"]
    assert report.overall_score == pytest.approx(0.80)
    assert record.overall_score == pytest.approx(0.80)
