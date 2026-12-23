"""Unit and property tests for domain/policy (POLICY.md §1–§3)."""

from __future__ import annotations

import random
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from ai_service.domain.models import Card, CardKind, Nugget, NuggetImportance
from ai_service.domain.policy import (
    ActiveCardState,
    BetaParams,
    CandidateProfile,
    CardNuggetSnapshot,
    JdSkill,
    NuggetEvidence,
    NuggetGrade,
    NuggetLabel,
    PolicyAction,
    PolicyConfig,
    SessionState,
    SkillLevel,
    SkillState,
    advance_difficulty,
    apply_guard_block,
    apply_nugget_label,
    decide_next_action,
    init_session_state,
    initial_beta,
    select_card_from_pool,
    snapshot_card,
    update_skill_state,
)


def test_init_ranks_gap_then_weight_then_uncertainty_and_marks_out_of_kb() -> None:
    profile = CandidateProfile(
        cv_id="cv1",
        jd_id="jd1",
        target_level=SkillLevel.MID,
        cv_skill_ids=("python", "sql"),
        jd_skills=(
            JdSkill(skill_id="python", required_level=SkillLevel.SENIOR, weight=0.9),
            JdSkill(skill_id="sql", required_level=SkillLevel.MID, weight=0.5),
            JdSkill(skill_id="k8s", required_level=SkillLevel.MID, weight=0.6),
            JdSkill(skill_id="docker", required_level=SkillLevel.JUNIOR, weight=0.8),
            JdSkill(skill_id="rust", required_level=SkillLevel.MID, weight=1.0),
        ),
        gap_skill_ids=("k8s", "docker"),
    )

    state = init_session_state(
        session_id="sess-1",
        profile=profile,
        available_skills={"python", "sql", "k8s", "docker"},
        previously_asked_card_ids=("c_prev_1", "c_prev_2", "c_prev_1"),
        max_turns=15,
    )

    # Gap skills first (docker weight 0.8 > k8s weight 0.6), then non-gap (python 0.9 > sql 0.5).
    assert state.skill_queue == ("docker", "k8s", "python", "sql")
    assert state.out_of_kb_skill_ids == ("rust",)
    assert state.asked_card_ids == ()
    assert state.prior_asked_card_ids == ("c_prev_1", "c_prev_2")

    # Priors: claimed -> (2, 1), unclaimed -> (1, 1)
    assert state.skill_states["python"].beta == BetaParams(2.0, 1.0)
    assert state.skill_states["docker"].beta == BetaParams(1.0, 1.0)

    # Starting difficulties from required_level
    assert state.skill_states["docker"].current_difficulty == 1  # JUNIOR (1..2)
    assert state.skill_states["k8s"].current_difficulty == 2  # MID (2..4)
    assert state.skill_states["python"].current_difficulty == 3  # SENIOR (3..5)


@pytest.mark.parametrize(
    ("importance", "label", "expected_alpha", "expected_beta"),
    [
        (NuggetImportance.CORE, NuggetLabel.COVERED, 2.0, 1.0),
        (NuggetImportance.CORE, NuggetLabel.PARTIAL, 1.5, 1.5),
        (NuggetImportance.CORE, NuggetLabel.MISSING, 1.0, 2.0),
        (NuggetImportance.CORE, NuggetLabel.CONTRADICTED, 1.0, 2.5),
        (NuggetImportance.CORE, NuggetLabel.OUT_OF_EVIDENCE, 1.0, 1.0),
        (NuggetImportance.DETAIL, NuggetLabel.COVERED, 1.5, 1.0),
        (NuggetImportance.DETAIL, NuggetLabel.PARTIAL, 1.25, 1.25),
        (NuggetImportance.DETAIL, NuggetLabel.MISSING, 1.0, 1.5),
        (NuggetImportance.DETAIL, NuggetLabel.CONTRADICTED, 1.0, 1.75),
        (NuggetImportance.DETAIL, NuggetLabel.OUT_OF_EVIDENCE, 1.0, 1.0),
    ],
)
def test_beta_update_table_matches_policy(
    importance: NuggetImportance,
    label: NuggetLabel,
    expected_alpha: float,
    expected_beta: float,
) -> None:
    updated = apply_nugget_label(BetaParams(1.0, 1.0), importance, label)
    assert updated.alpha == pytest.approx(expected_alpha)
    assert updated.beta == pytest.approx(expected_beta)


def test_every_nugget_updates_beta_and_out_of_evidence_adds_study_chunks() -> None:
    card = ActiveCardState(
        card_id="c1",
        skill_id="python",
        kind=CardKind.MAIN,
        difficulty=2,
        question_text="Explain GIL",
        nuggets=(
            CardNuggetSnapshot("n1", "GIL serializes bytecode", NuggetImportance.CORE, ("ch1",)),
            CardNuggetSnapshot("n2", "Same chunk nugget", NuggetImportance.CORE, ("ch1",)),
            CardNuggetSnapshot("n3", "Off-KB topic", NuggetImportance.DETAIL, ("ch2",)),
        ),
    )
    ss = SkillState(skill_id="python", beta=BetaParams(1.0, 1.0))

    updated, evidences = update_skill_state(
        ss,
        card,
        grades=(
            NuggetGrade("n1", NuggetLabel.COVERED, quote="GIL locks bytecode"),
            NuggetGrade("n2", NuggetLabel.COVERED, quote="repeated chunk"),
            NuggetGrade("n3", NuggetLabel.OUT_OF_EVIDENCE, out_of_evidence_chunk_ids=("ch_study",)),
        ),
    )

    # Both n1 and n2 update alpha (+1.0 each) even though they share ch1;
    # seen_chunk_ids is still recorded, and n3 out_of_evidence leaves Beta unchanged.
    assert updated.beta == BetaParams(3.0, 1.0)
    assert updated.seen_chunk_ids == ("ch1",)
    assert updated.study_chunk_ids == ("ch_study",)
    assert len(evidences) == 3


def test_guard_block_first_repeats_second_marks_all_missing_and_advances() -> None:
    profile = CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0),),
    )
    state = init_session_state("s1", profile, available_skills={"python"})
    card = ActiveCardState(
        card_id="c1",
        skill_id="python",
        kind=CardKind.MAIN,
        difficulty=2,
        question_text="Q1",
        nuggets=(
            CardNuggetSnapshot("n1", "Core 1", NuggetImportance.CORE, ("ch1",)),
            CardNuggetSnapshot("n2", "Detail 1", NuggetImportance.DETAIL, ("ch2",)),
        ),
    )
    state = type(state)(**{**state.__dict__, "current_card": card})

    # 1st block -> REPEAT, Beta and total_turns unchanged.
    s1, act1, target1, ev1 = apply_guard_block(state)
    assert act1 == PolicyAction.REPEAT
    assert target1 is None
    assert ev1 == ()
    assert s1.consecutive_guard_blocks == 1
    assert s1.total_turns == 0
    assert s1.skill_states["python"].beta == BetaParams(1.0, 1.0)

    # 2nd consecutive block -> all nuggets MISSING, Beta updated (+1.5), turn incremented.
    s2, act2, target2, ev2 = apply_guard_block(s1)
    assert s2.consecutive_guard_blocks == 0
    assert s2.total_turns == 1
    assert s2.skill_states["python"].turns_asked == 1
    assert s2.skill_states["python"].beta == BetaParams(1.0, 2.5)
    assert len(ev2) == 2
    assert all(e.label == NuggetLabel.MISSING for e in ev2)
    assert act2 == PolicyAction.PROBE
    assert target2 == "n1"


def test_action_selection_priority_and_switch_conditions() -> None:
    profile = CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0), JdSkill("sql", SkillLevel.MID, 0.8)),
    )
    state = init_session_state("s1", profile, available_skills={"python", "sql"})

    # 1. Core contradicted takes priority over core missing
    ev_both = (
        NuggetEvidence("python", "n_miss", "t", NuggetImportance.CORE, NuggetLabel.MISSING),
        NuggetEvidence("python", "n_contra", "t", NuggetImportance.CORE, NuggetLabel.CONTRADICTED),
    )
    assert decide_next_action(state, ev_both) == (PolicyAction.DIAGNOSE, "n_contra")

    # 2. Core missing/partial -> PROBE
    ev_probe = (
        NuggetEvidence("python", "n_part", "t", NuggetImportance.CORE, NuggetLabel.PARTIAL),
    )
    assert decide_next_action(state, ev_probe) == (PolicyAction.PROBE, "n_part")

    # 3. All core covered -> ADVANCE
    ev_adv = (
        NuggetEvidence("python", "n_cov", "t", NuggetImportance.CORE, NuggetLabel.COVERED),
        NuggetEvidence("python", "n_det", "t", NuggetImportance.DETAIL, NuggetLabel.MISSING),
    )
    assert decide_next_action(state, ev_adv) == (PolicyAction.ADVANCE, None)

    # 4. Switch when variance < 0.01
    low_var_skill = SkillState(skill_id="python", beta=BetaParams(14.0, 2.0), turns_asked=1)
    assert low_var_skill.beta.variance < 0.01
    s_low_var = type(state)(
        **{**state.__dict__, "skill_states": {**state.skill_states, "python": low_var_skill}}
    )
    assert decide_next_action(s_low_var, ev_adv) == (PolicyAction.SWITCH_SKILL, None)

    # 5. Switch when turns_asked >= 4
    max_t_skill = SkillState(skill_id="python", beta=BetaParams(1.0, 1.0), turns_asked=4)
    s_max_t = type(state)(
        **{**state.__dict__, "skill_states": {**state.skill_states, "python": max_t_skill}}
    )
    assert decide_next_action(s_max_t, ev_adv) == (PolicyAction.SWITCH_SKILL, None)

    # 6. End session when total_turns >= max_turns
    s_done = type(state)(**{**state.__dict__, "total_turns": 15, "max_turns": 15})
    assert decide_next_action(s_done, ev_adv) == (PolicyAction.END_SESSION, None)


def test_action_order_diagnose_probe_before_switch_skill() -> None:
    """POLICY.md §3: diagnose -> probe take precedence over switch_skill (Var < 0.02 / T_max)."""
    profile = CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0), JdSkill("sql", SkillLevel.MID, 0.8)),
    )
    state = init_session_state("s1", profile, available_skills={"python", "sql"})

    ev_contra = (
        NuggetEvidence("python", "n_c", "t", NuggetImportance.CORE, NuggetLabel.CONTRADICTED),
    )
    ev_missing = (
        NuggetEvidence("python", "n_m", "t", NuggetImportance.CORE, NuggetLabel.MISSING),
    )
    ev_covered = (
        NuggetEvidence("python", "n_ok", "t", NuggetImportance.CORE, NuggetLabel.COVERED),
    )

    # Low variance (< 0.02) AND T_max reached (turns_asked == 4)
    saturated_skill = SkillState(skill_id="python", beta=BetaParams(10.0, 2.0), turns_asked=4)
    assert saturated_skill.beta.variance < 0.02
    s_sat = type(state)(
        **{**state.__dict__, "skill_states": {**state.skill_states, "python": saturated_skill}}
    )

    assert decide_next_action(s_sat, ev_contra) == (PolicyAction.DIAGNOSE, "n_c")
    assert decide_next_action(s_sat, ev_missing) == (PolicyAction.PROBE, "n_m")
    assert decide_next_action(s_sat, ev_covered) == (PolicyAction.SWITCH_SKILL, None)


def test_advance_difficulty_clamps_to_jd_range() -> None:
    cfg = PolicyConfig()
    assert advance_difficulty(1, SkillLevel.JUNIOR, cfg) == 2
    assert advance_difficulty(2, SkillLevel.JUNIOR, cfg) == 2
    assert advance_difficulty(3, SkillLevel.SENIOR, cfg) == 4
    assert advance_difficulty(5, SkillLevel.SENIOR, cfg) == 5


def test_card_selection_skips_rejected_and_prefers_unasked() -> None:
    cards = [
        Card(
            card_id="c_rej",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Rejected",
            difficulty=2,
            rejected_at=datetime.now(tz=UTC),
        ),
        Card(
            card_id="c1",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Q1",
            difficulty=2,
        ),
        Card(
            card_id="c2",
            skill_ids=("python",),
            kind=CardKind.MAIN,
            question_text="Q2",
            difficulty=3,
        ),
    ]

    picked1 = select_card_from_pool(cards, skill_id="python", kind=CardKind.MAIN, difficulty=2)
    assert picked1 is not None and picked1.card_id == "c1"

    picked2 = select_card_from_pool(
        cards, skill_id="python", kind=CardKind.MAIN, difficulty=2, exclude_ids=("c1",)
    )
    assert picked2 is not None and picked2.card_id == "c2"

    # When all non-rejected cards are excluded in the current session, return None.
    picked3 = select_card_from_pool(
        cards, skill_id="python", kind=CardKind.MAIN, difficulty=2, exclude_ids=("c1", "c2")
    )
    assert picked3 is None

    # Cards from prior sessions (`prior_exclude_ids`) are avoided while unasked cards exist,
    # and only reused when the unasked bank is exhausted.
    picked4 = select_card_from_pool(
        cards, skill_id="python", kind=CardKind.MAIN, difficulty=2, prior_exclude_ids=("c1",)
    )
    assert picked4 is not None and picked4.card_id == "c2"

    picked5 = select_card_from_pool(
        cards,
        skill_id="python",
        kind=CardKind.MAIN,
        difficulty=2,
        prior_exclude_ids=("c1", "c2"),
    )
    assert picked5 is not None and picked5.card_id == "c1"


def test_property_beta_positive_turns_bounded_no_premature_repeat() -> None:
    """Deterministic property test across 200 randomized trajectories."""
    rng = random.Random(42)
    labels = list(NuggetLabel)
    importances = [NuggetImportance.CORE, NuggetImportance.DETAIL]

    for seed_idx in range(200):
        claimed = rng.choice([True, False])
        beta = initial_beta(claimed)
        for _ in range(20):
            imp = rng.choice(importances)
            lbl = rng.choice(labels)
            beta = apply_nugget_label(beta, imp, lbl)
            assert beta.alpha > 0.0
            assert beta.beta > 0.0
            assert 0.0 < beta.mean < 1.0
            assert beta.variance > 0.0

        # Card selection never repeats while unasked cards exist
        n_cards = rng.randint(2, 6)
        pool = [
            Card(
                card_id=f"s{seed_idx}_c{i}",
                skill_ids=("python",),
                kind=CardKind.MAIN,
                question_text=f"Q{i}",
                difficulty=rng.randint(1, 5),
                nuggets=(Nugget(f"n{i}", f"s{seed_idx}_c{i}", "text"),),
            )
            for i in range(n_cards)
        ]
        asked: list[str] = []
        for _ in range(n_cards):
            picked = select_card_from_pool(
                pool,
                skill_id="python",
                kind=CardKind.MAIN,
                difficulty=rng.randint(1, 5),
                exclude_ids=asked,
            )
            assert picked is not None
            assert picked.card_id not in asked
            asked.append(picked.card_id)
            snap = snapshot_card(picked, "python")
            assert snap.card_id == picked.card_id


def _five_nugget_card(*, shared_chunks: bool) -> ActiveCardState:
    chunks = (
        (("ch1",), ("ch1",), ("ch2",), ("ch1",), ("ch2",))
        if shared_chunks
        else (("ch1",), ("ch2",), ("ch3",), ("ch4",), ("ch5",))
    )
    return ActiveCardState(
        card_id="c-5n",
        skill_id="python",
        kind=CardKind.MAIN,
        difficulty=2,
        question_text="Explain GIL",
        nuggets=(
            CardNuggetSnapshot("n1", "Core 1", NuggetImportance.CORE, chunks[0]),
            CardNuggetSnapshot("n2", "Core 2", NuggetImportance.CORE, chunks[1]),
            CardNuggetSnapshot("n3", "Core 3", NuggetImportance.CORE, chunks[2]),
            CardNuggetSnapshot("n4", "Detail 1", NuggetImportance.DETAIL, chunks[3]),
            CardNuggetSnapshot("n5", "Detail 2", NuggetImportance.DETAIL, chunks[4]),
        ),
    )


def test_j5_exact_beta_scores_with_and_without_shared_chunks() -> None:
    """3 core + 2 detail (weight 4.0) give exact expected means regardless of chunk sharing."""
    for shared_chunks in (False, True):
        card = _five_nugget_card(shared_chunks=shared_chunks)

        # Prior (1, 1)
        ss_unclaimed = SkillState(skill_id="python", beta=initial_beta(claimed_in_cv=False))
        all_missing = [NuggetGrade(n.nugget_id, NuggetLabel.MISSING) for n in card.nuggets]
        all_covered = [NuggetGrade(n.nugget_id, NuggetLabel.COVERED) for n in card.nuggets]
        all_partial = [NuggetGrade(n.nugget_id, NuggetLabel.PARTIAL) for n in card.nuggets]

        u_miss, _ = update_skill_state(ss_unclaimed, card, all_missing)
        u_cov, _ = update_skill_state(ss_unclaimed, card, all_covered)
        u_part, _ = update_skill_state(ss_unclaimed, card, all_partial)
        assert u_miss.beta.mean == pytest.approx(1.0 / 6.0)
        assert u_cov.beta.mean == pytest.approx(5.0 / 6.0)
        assert u_part.beta.mean == pytest.approx(0.5)

        # Prior (2, 1)
        ss_claimed = SkillState(skill_id="python", beta=initial_beta(claimed_in_cv=True))
        c_miss, _ = update_skill_state(ss_claimed, card, all_missing, claimed_in_cv=True)
        c_cov, _ = update_skill_state(ss_claimed, card, all_covered, claimed_in_cv=True)
        assert c_miss.beta.mean == pytest.approx(2.0 / 7.0)
        assert c_cov.beta.mean == pytest.approx(6.0 / 7.0)


def test_j5_two_guard_blocks_mark_all_shared_chunk_nuggets_missing() -> None:
    profile = CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0),),
    )
    state = init_session_state("s1", profile, available_skills={"python"})
    card = _five_nugget_card(shared_chunks=True)
    state = type(state)(**{**state.__dict__, "current_card": card})

    s1, act1, _, _ = apply_guard_block(state)
    assert act1 == PolicyAction.REPEAT
    s2, act2, _, ev2 = apply_guard_block(s1)
    assert act2 != PolicyAction.REPEAT
    assert len(ev2) == 5
    assert all(e.label == NuggetLabel.MISSING for e in ev2)
    assert s2.skill_states["python"].beta.mean == pytest.approx(1.0 / 6.0)


def test_j5_followup_missing_to_covered_raises_score_with_shared_chunk() -> None:
    """Follow-up turning missing->covered raises Beta mean even when chunk is shared."""
    main_card = ActiveCardState(
        card_id="c-main",
        skill_id="python",
        kind=CardKind.MAIN,
        difficulty=2,
        question_text="Q1",
        nuggets=(
            CardNuggetSnapshot("n1", "Core 1", NuggetImportance.CORE, ("ch1",)),
            CardNuggetSnapshot("n2", "Core 2", NuggetImportance.CORE, ("ch1",)),
        ),
    )
    ss0 = SkillState(skill_id="python", beta=BetaParams(1.0, 1.0))
    ss1, _ = update_skill_state(
        ss0,
        main_card,
        grades=(
            NuggetGrade("n1", NuggetLabel.COVERED, quote="c1"),
            NuggetGrade("n2", NuggetLabel.MISSING),
        ),
    )
    assert ss1.beta == BetaParams(2.0, 2.0)

    probe_card = ActiveCardState(
        card_id="c-probe",
        skill_id="python",
        kind=CardKind.PROBE,
        difficulty=2,
        question_text="Q2",
        nuggets=(CardNuggetSnapshot("n2", "Core 2", NuggetImportance.CORE, ("ch1",)),),
    )
    ss2, _ = update_skill_state(
        ss1,
        probe_card,
        grades=(NuggetGrade("n2", NuggetLabel.COVERED, quote="c2"),),
    )
    # n2 replaced in place (not counted twice): Beta(1+1+1, 1) = Beta(3, 1), mean 0.75 > 0.5.
    assert ss2.beta == BetaParams(3.0, 1.0)
    assert ss2.beta.mean > ss1.beta.mean
    assert len(ss2.evidences) == 2


def test_j5_single_skill_not_finished_after_one_strong_turn() -> None:
    """With variance_threshold=0.01, Beta(5, 1) (variance ~0.0198) does not end the session."""
    profile = CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=(JdSkill("python", SkillLevel.MID, 1.0),),
    )
    state = init_session_state("s1", profile, available_skills={"python"})
    card = _five_nugget_card(shared_chunks=False)
    grades = [NuggetGrade(n.nugget_id, NuggetLabel.COVERED) for n in card.nuggets]

    updated_skill, turn_evidences = update_skill_state(
        state.skill_states["python"], card, grades
    )
    updated_skill = SkillState(
        skill_id=updated_skill.skill_id,
        beta=updated_skill.beta,
        turns_asked=1,
        current_difficulty=updated_skill.current_difficulty,
        seen_chunk_ids=updated_skill.seen_chunk_ids,
        evidences=updated_skill.evidences,
        study_chunk_ids=updated_skill.study_chunk_ids,
    )
    state_after = type(state)(
        **{
            **state.__dict__,
            "current_card": card,
            "total_turns": 1,
            "skill_states": {"python": updated_skill},
        }
    )
    action, _ = decide_next_action(state_after, turn_evidences)
    assert updated_skill.beta == BetaParams(5.0, 1.0)
    assert updated_skill.beta.variance >= PolicyConfig().variance_threshold
    assert action != PolicyAction.END_SESSION


def _state_after_turns(max_turns: int, skills: tuple[str, ...], turns_asked: int) -> SessionState:
    profile = CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=tuple(JdSkill(s, SkillLevel.MID, 1.0) for s in skills),
    )
    state = init_session_state(
        "s1", profile, available_skills=set(skills), max_turns=max_turns
    )
    first = state.skill_queue[0]
    asked = replace(state.skill_states[first], turns_asked=turns_asked)
    return replace(
        state,
        total_turns=turns_asked,
        skill_states={**state.skill_states, first: asked},
    )


@pytest.mark.parametrize(
    ("max_turns", "skills", "turns_asked", "expected"),
    [
        # Short session: after two turns the next skill comes first, even with a core gap.
        (3, ("a", "b", "c"), 1, PolicyAction.PROBE),
        (3, ("a", "b", "c"), 2, PolicyAction.SWITCH_SKILL),
        # Two skills share five turns as 3 + 2.
        (5, ("a", "b"), 2, PolicyAction.PROBE),
        (5, ("a", "b"), 3, PolicyAction.SWITCH_SKILL),
        # A single skill keeps the whole short session.
        (7, ("a",), 5, PolicyAction.PROBE),
        # A longer session keeps the follow-up at the four-turn cap.
        (15, ("a", "b"), 4, PolicyAction.PROBE),
    ],
)
def test_short_session_spreads_turns_over_skills(
    max_turns: int, skills: tuple[str, ...], turns_asked: int, expected: PolicyAction
) -> None:
    state = _state_after_turns(max_turns, skills, turns_asked)
    missing = (NuggetEvidence("a", "n", "t", NuggetImportance.CORE, NuggetLabel.MISSING),)
    assert decide_next_action(state, missing)[0] == expected


def test_single_skill_short_session_does_not_end_early() -> None:
    state = _state_after_turns(7, ("a",), 5)
    covered = (NuggetEvidence("a", "n", "t", NuggetImportance.CORE, NuggetLabel.COVERED),)
    assert decide_next_action(state, covered)[0] == PolicyAction.ADVANCE


def test_single_skill_long_session_uses_all_chosen_turns() -> None:
    """A confident score must not end a one-topic session before the chosen turn count."""
    covered = (NuggetEvidence("a", "n", "t", NuggetImportance.CORE, NuggetLabel.COVERED),)
    for turns in (2, 5, 9):
        state = _state_after_turns(10, ("a",), turns)
        sure = SkillState(skill_id="a", beta=BetaParams(40.0, 2.0), turns_asked=turns)
        state = type(state)(**{**state.__dict__, "skill_states": {"a": sure}})
        assert sure.beta.variance < PolicyConfig().variance_threshold
        assert decide_next_action(state, covered)[0] == PolicyAction.ADVANCE
    assert decide_next_action(_state_after_turns(10, ("a",), 10), covered)[0] == (
        PolicyAction.END_SESSION
    )
