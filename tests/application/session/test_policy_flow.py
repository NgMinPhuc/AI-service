"""Application-layer tests: 15-turn deterministic scenario, report, and proto mapper."""

from __future__ import annotations

import pytest
from scipy.stats import beta as beta_dist

from ai_service.application.session import (
    SchemaVersionError,
    apply_turn_policy,
    build_report,
    init_session,
    report_to_proto,
    session_state_from_proto,
    session_state_to_proto,
)
from ai_service.domain.models import Card, CardKind, Nugget, NuggetImportance
from ai_service.domain.policy import (
    CandidateProfile,
    JdSkill,
    NuggetGrade,
    NuggetLabel,
    PolicyAction,
    SkillLevel,
)
from ai_service.infrastructure.postgres.card_bank import InMemoryCardBank


def _make_bank() -> InMemoryCardBank:
    cards: list[Card] = []
    for skill in ("docker", "python", "sql", "redis", "k8s", "kafka"):
        for d in range(1, 6):
            cid = f"{skill}_main_{d}"
            cards.append(
                Card(
                    card_id=cid,
                    skill_ids=(skill,),
                    kind=CardKind.MAIN,
                    question_text=f"{skill} main Q d={d}",
                    difficulty=d,
                    nuggets=(
                        Nugget(
                            nugget_id=f"{cid}_n1",
                            card_id=cid,
                            text=f"{skill} core nugget {d}",
                            importance=NuggetImportance.CORE,
                            chunk_ids=(f"{cid}_ch1",),
                        ),
                        Nugget(
                            nugget_id=f"{cid}_n2",
                            card_id=cid,
                            text=f"{skill} detail nugget {d}",
                            importance=NuggetImportance.DETAIL,
                            chunk_ids=(f"{cid}_ch2",),
                        ),
                    ),
                )
            )
        # Add probe and diagnose cards per skill
        for kind in (CardKind.PROBE, CardKind.DIAGNOSE):
            cid = f"{skill}_{kind.value}_1"
            cards.append(
                Card(
                    card_id=cid,
                    skill_ids=(skill,),
                    kind=kind,
                    question_text=f"{skill} {kind.value} Q",
                    difficulty=2,
                    parent_card_id=f"{skill}_main_2",
                    nuggets=(
                        Nugget(
                            nugget_id=f"{cid}_n1",
                            card_id=cid,
                            text=f"{skill} {kind.value} core",
                            importance=NuggetImportance.CORE,
                            chunk_ids=(f"{cid}_ch1",),
                        ),
                    ),
                )
            )
    return InMemoryCardBank(cards)


@pytest.mark.asyncio
async def test_15_turn_deterministic_scenario_and_report() -> None:
    bank = _make_bank()
    profile = CandidateProfile(
        cv_id="cv-1",
        jd_id="jd-1",
        target_level=SkillLevel.MID,
        cv_skill_ids=("python", "sql"),
        jd_skills=(
            JdSkill("docker", SkillLevel.MID, 0.4),
            JdSkill("python", SkillLevel.MID, 0.3),
            JdSkill("sql", SkillLevel.MID, 0.2),
            JdSkill("redis", SkillLevel.MID, 0.15),
            JdSkill("k8s", SkillLevel.MID, 0.12),
            JdSkill("kafka", SkillLevel.MID, 0.1),
            JdSkill("graphql", SkillLevel.MID, 0.1),  # out_of_kb
        ),
        gap_skill_ids=("docker", "redis"),
    )

    state = await init_session(
        session_id="sess-15",
        profile=profile,
        card_picker=bank,
        previously_asked_card_ids=("docker_main_1",),
        max_turns=15,
    )
    assert state.skill_queue == ("docker", "redis", "k8s", "kafka", "python", "sql")
    assert state.out_of_kb_skill_ids == ("graphql",)
    assert state.current_card is not None
    assert state.current_card.card_id == "docker_main_2"

    # Soft-delete the active card mid-session: active snapshot must still work cleanly.
    await bank.reject_card("docker_main_2", "admin soft-delete")

    # Turn 0 (guard block 1): REPEAT, does not count as a turn.
    r_guard = await apply_turn_policy(state=state, card_picker=bank, guard_blocked=True)
    assert r_guard.action == PolicyAction.REPEAT
    assert r_guard.state.total_turns == 0
    assert r_guard.state.current_card == state.current_card
    state = r_guard.state

    # Run 15 real turns with deterministic grading pattern.
    actions_seen: list[PolicyAction] = []
    for turn in range(15):
        assert not state.session_finished
        assert state.current_card is not None
        nuggets = state.current_card.nuggets

        if turn == 0:
            # Contradicted core -> triggers DIAGNOSE
            grades = [NuggetGrade(nuggets[0].nugget_id, NuggetLabel.CONTRADICTED, quote="wrong")]
        elif turn == 1:
            # Partial core -> triggers PROBE
            grades = [NuggetGrade(nuggets[0].nugget_id, NuggetLabel.PARTIAL, quote="half")]
        elif turn == 2:
            # Covered core + out_of_evidence detail -> triggers ADVANCE + study_chunk
            grades = [
                NuggetGrade(nuggets[0].nugget_id, NuggetLabel.COVERED, quote="good"),
            ]
            if len(nuggets) > 1:
                grades.append(
                    NuggetGrade(
                        nuggets[1].nugget_id,
                        NuggetLabel.OUT_OF_EVIDENCE,
                        out_of_evidence_chunk_ids=("extra_study_ch",),
                    )
                )
        else:
            grades = [NuggetGrade(n.nugget_id, NuggetLabel.COVERED, quote="solid") for n in nuggets]

        res = await apply_turn_policy(state=state, card_picker=bank, grades=grades)
        actions_seen.append(res.action)
        state = res.state
        assert state.total_turns <= 15

    assert state.total_turns == 15
    assert state.session_finished is True
    assert actions_seen[0] == PolicyAction.DIAGNOSE
    assert actions_seen[1] == PolicyAction.ADVANCE
    assert actions_seen[-1] == PolicyAction.END_SESSION
    assert PolicyAction.SWITCH_SKILL in actions_seen

    # Build report and verify Beta CI via scipy and weighted overall score.
    report = build_report(state, skill_names={"docker": "Docker"})
    assert report.session_id == "sess-15"
    assert report.total_turns == 15
    assert report.out_of_kb_skill_ids == ("graphql",)
    assert len(report.skill_reports) == 4
    assert all(sr.turns_asked > 0 for sr in report.skill_reports)

    docker_report = report.skill_reports[0]
    assert docker_report.skill_name == "Docker"
    expected_lo = float(beta_dist.ppf(0.025, docker_report.score.alpha, docker_report.score.beta))
    expected_hi = float(beta_dist.ppf(0.975, docker_report.score.alpha, docker_report.score.beta))
    assert docker_report.score.ci_lower == pytest.approx(expected_lo)
    assert docker_report.score.ci_upper == pytest.approx(expected_hi)
    assert "docker_main_2_ch1" in docker_report.study_chunk_ids  # from contradicted nugget
    assert 0.0 <= report.overall_score <= 1.0

    # Proto roundtrip for report
    pb_report = report_to_proto(report)
    assert pb_report.session_id == "sess-15"
    assert len(pb_report.skill_reports) == 4
    assert len(pb_report.out_of_kb_skills) == 1
    assert pb_report.out_of_kb_skills[0].skill_id == "graphql"


@pytest.mark.asyncio
async def test_proto_mapper_roundtrip_and_schema_version_check() -> None:
    bank = _make_bank()
    profile = CandidateProfile(
        cv_id="cv-2",
        jd_id="jd-2",
        target_level=SkillLevel.SENIOR,
        cv_skill_ids=("python",),
        jd_skills=(JdSkill("python", SkillLevel.SENIOR, 1.0),),
    )
    state = await init_session(session_id="sess-rt", profile=profile, card_picker=bank)

    pb = session_state_to_proto(state)
    restored = session_state_from_proto(pb)
    assert restored == state

    # Mismatched schema_version -> SchemaVersionError (FAILED_PRECONDITION)
    pb.schema_version = 99
    with pytest.raises(SchemaVersionError) as exc_info:
        session_state_from_proto(pb, expected_schema_version=1)
    assert exc_info.value.grpc_status_name == "FAILED_PRECONDITION"


@pytest.mark.asyncio
async def test_exhausted_cards_switches_skill_instead_of_repeating() -> None:
    """When all cards for the active skill are already asked, policy switches to the next skill."""
    cards = [
        Card(
            card_id="py_1",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Python Q1",
            difficulty=2,
            nuggets=(Nugget("py_n1", "py_1", "core", NuggetImportance.CORE, ("ch1",)),),
        ),
        Card(
            card_id="sql_1",
            skill_ids=("sql",),
            kind=CardKind.MAIN,
            question_text="SQL Q1",
            difficulty=2,
            nuggets=(Nugget("sql_n1", "sql_1", "core", NuggetImportance.CORE, ("ch2",)),),
        ),
    ]
    bank = InMemoryCardBank(cards)
    profile = CandidateProfile(
        cv_id="cv-exhaust",
        jd_id="jd-exhaust",
        target_level=SkillLevel.MID,
        jd_skills=(JdSkill("python", SkillLevel.MID, 0.6), JdSkill("sql", SkillLevel.MID, 0.4)),
    )
    state = await init_session(session_id="s-exhaust", profile=profile, card_picker=bank)
    assert state.current_card is not None
    assert state.current_card.card_id == "py_1"

    # Answering py_1 exhausts python cards -> must SWITCH_SKILL to sql_1, never repeat py_1.
    res = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=[NuggetGrade("py_n1", NuggetLabel.COVERED, quote="good")],
    )
    assert res.action == PolicyAction.SWITCH_SKILL
    assert res.state.current_card is not None
    assert res.state.current_card.card_id == "sql_1"


@pytest.mark.asyncio
async def test_prior_asked_cards_reused_when_all_used() -> None:
    """When all cards were asked in prior sessions, init_session reuses them instead of failing."""
    cards = [
        Card(
            card_id="py_1",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Python Q1",
            difficulty=2,
            nuggets=(Nugget("py_n1", "py_1", "core", NuggetImportance.CORE, ("ch1",)),),
        ),
    ]
    bank = InMemoryCardBank(cards)
    profile = CandidateProfile(
        cv_id="cv-reuse",
        jd_id="jd-reuse",
        target_level=SkillLevel.MID,
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0),),
    )

    state = await init_session(
        session_id="s-reuse",
        profile=profile,
        card_picker=bank,
        previously_asked_card_ids=("py_1",),
    )
    assert not state.session_finished
    assert state.current_card is not None
    assert state.current_card.card_id == "py_1"
    assert state.asked_card_ids == ("py_1",)
    assert state.prior_asked_card_ids == ("py_1",)

    # Current-session asked cards are still hard-excluded (not repeated in the same session).
    res = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=[NuggetGrade("py_n1", NuggetLabel.COVERED, quote="good")],
    )
    assert res.action == PolicyAction.END_SESSION
    assert res.state.session_finished
    assert res.state.current_card is None


@pytest.mark.asyncio
async def test_prior_asked_cards_prefers_unasked_then_reuses() -> None:
    """Unasked cards are preferred over prior-asked cards; prior-asked are reused once exhausted."""
    cards = [
        Card(
            card_id="py_1",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Python Q1 (prior)",
            difficulty=2,
            nuggets=(Nugget("py_n1", "py_1", "core", NuggetImportance.CORE, ("ch1",)),),
        ),
        Card(
            card_id="py_2",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Python Q2 (fresh)",
            difficulty=2,
            nuggets=(Nugget("py_n2", "py_2", "core", NuggetImportance.CORE, ("ch2",)),),
        ),
    ]
    bank = InMemoryCardBank(cards)
    profile = CandidateProfile(
        cv_id="cv-pref",
        jd_id="jd-pref",
        target_level=SkillLevel.MID,
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0),),
    )

    state = await init_session(
        session_id="s-pref",
        profile=profile,
        card_picker=bank,
        previously_asked_card_ids=("py_1",),
    )
    assert state.current_card is not None
    assert state.current_card.card_id == "py_2"
    assert state.asked_card_ids == ("py_2",)
    assert state.prior_asked_card_ids == ("py_1",)

    # Next ADVANCE has no unasked cards left -> reuses prior-asked py_1.
    res = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=[NuggetGrade("py_n2", NuggetLabel.COVERED, quote="good")],
    )
    assert res.action == PolicyAction.ADVANCE
    assert res.state.current_card is not None
    assert res.state.current_card.card_id == "py_1"
    assert res.state.asked_card_ids == ("py_2", "py_1")

    # Both cards are now in current-session asked_card_ids -> hard-excluded -> END_SESSION.
    res2 = await apply_turn_policy(
        state=res.state,
        card_picker=bank,
        grades=[NuggetGrade("py_n1", NuggetLabel.COVERED, quote="good")],
    )
    assert res2.action == PolicyAction.END_SESSION
    assert res2.state.session_finished


@pytest.mark.asyncio
async def test_proto_roundtrip_prior_asked_and_backward_compat() -> None:
    """prior_asked_card_ids survives proto round-trip and old states without it still load."""
    from ai import session_state_pb2

    cards = [
        Card(
            card_id="py_1",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Python Q1",
            difficulty=2,
            nuggets=(Nugget("py_n1", "py_1", "core", NuggetImportance.CORE, ("ch1",)),),
        ),
    ]
    bank = InMemoryCardBank(cards)
    profile = CandidateProfile(
        cv_id="cv-pb",
        jd_id="jd-pb",
        target_level=SkillLevel.MID,
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0),),
    )
    state = await init_session(
        session_id="s-pb",
        profile=profile,
        card_picker=bank,
        previously_asked_card_ids=("py_1", "old_card"),
    )

    pb = session_state_to_proto(state)
    raw = pb.SerializeToString()
    pb_loaded = session_state_pb2.SessionState()
    pb_loaded.ParseFromString(raw)
    restored = session_state_from_proto(pb_loaded)
    assert restored.prior_asked_card_ids == ("py_1", "old_card")
    assert restored.asked_card_ids == ("py_1",)

    # Simulate an old serialized SessionState without field 15 (prior_asked_card_ids).
    pb_old = session_state_to_proto(state)
    pb_old.ClearField("prior_asked_card_ids")
    old_loaded = session_state_pb2.SessionState()
    old_loaded.ParseFromString(pb_old.SerializeToString())
    restored_old = session_state_from_proto(old_loaded)
    assert restored_old.prior_asked_card_ids == ()
    assert restored_old.asked_card_ids == ("py_1",)
