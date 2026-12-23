"""Focused tests for Bug A9: nuggetless follow-up matching, replacement, and Beta replay."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from ai_service.application.session import (
    apply_turn_policy,
    build_report,
    init_session,
    session_state_from_proto,
    session_state_to_proto,
)
from ai_service.domain.models import Card, CardKind, Chunk, Nugget, NuggetImportance
from ai_service.domain.policy import (
    CandidateProfile,
    JdSkill,
    NuggetGrade,
    NuggetLabel,
    PolicyAction,
    PolicyConfig,
    SkillLevel,
    replay_skill_beta,
    snapshot_card,
    update_skill_state,
)
from ai_service.infrastructure.fakes.models import FakeReranker
from ai_service.infrastructure.postgres.card_bank import InMemoryCardBank


class _ScoreMapReranker(FakeReranker):
    """Reranker returning predetermined scores by (query, chunk_id) or callable."""

    def __init__(self, scorer: Any) -> None:
        self._scorer = scorer
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        *,
        top_n: int = 5,
    ) -> list[Chunk]:
        self.calls.append((query, [c.chunk_id for c in chunks]))
        scored = [replace(c, score=float(self._scorer(query, c))) for c in chunks]
        scored.sort(key=lambda c: (-c.score, c.chunk_id))
        return scored[:top_n]


def _profile(*, claimed: bool = False) -> CandidateProfile:
    return CandidateProfile(
        cv_id="cv-1",
        jd_id="jd-1",
        target_level=SkillLevel.MID,
        jd_skills=(JdSkill(skill_id="python", required_level=SkillLevel.MID, weight=1.0),),
        cv_skill_ids=("python",) if claimed else (),
    )


def _main_card(
    card_id: str = "main-1",
    *,
    nuggets: tuple[Nugget, ...] | None = None,
) -> Card:
    if nuggets is None:
        nuggets = (
            Nugget(
                nugget_id="n-1",
                card_id=card_id,
                text="GIL serializes Python bytecode execution",
                importance=NuggetImportance.CORE,
                chunk_ids=("ch-1",),
            ),
            Nugget(
                nugget_id="n-2",
                card_id=card_id,
                text="Use multiprocessing for CPU-bound work",
                importance=NuggetImportance.CORE,
                chunk_ids=("ch-2",),
            ),
        )
    return Card(
        card_id=card_id,
        skill_ids=("python",),
        kind=CardKind.MAIN,
        question_text="Explain Python GIL and CPU-bound parallelism.",
        difficulty=2,
        nuggets=nuggets,
    )


def _follow_up_card(
    card_id: str,
    *,
    parent_card_id: str,
    kind: CardKind = CardKind.PROBE,
    question_text: str = "How does multiprocessing bypass the GIL?",
) -> Card:
    return Card(
        card_id=card_id,
        skill_ids=("python",),
        kind=kind,
        question_text=question_text,
        difficulty=2,
        parent_card_id=parent_card_id,
        nuggets=(),
    )


def test_replay_unchanged_evidences_matches_incremental_beta() -> None:
    """Replaying unchanged evidences from the prior equals incremental Beta exactly."""
    cfg = PolicyConfig()
    card = _main_card(
        nuggets=(
            Nugget("n-1", "main-1", "Nugget 1", NuggetImportance.CORE, ("ch-a",)),
            Nugget("n-2", "main-1", "Nugget 2", NuggetImportance.DETAIL, ("ch-a",)),
            Nugget("n-3", "main-1", "Nugget 3", NuggetImportance.CORE, ("ch-b",)),
            Nugget("n-4", "main-1", "Nugget 4", NuggetImportance.DETAIL, ("ch-c",)),
        )
    )
    active = snapshot_card(card, "python")
    from ai_service.domain.policy import SkillState, initial_beta

    skill_state = SkillState(
        skill_id="python",
        beta=initial_beta(True, cfg),
        turns_asked=0,
        current_difficulty=2,
    )
    grades = (
        NuggetGrade("n-1", NuggetLabel.COVERED, "q1"),
        NuggetGrade("n-2", NuggetLabel.MISSING, ""),
        NuggetGrade("n-3", NuggetLabel.PARTIAL, "q3"),
        NuggetGrade("n-4", NuggetLabel.OUT_OF_EVIDENCE, ""),
    )
    updated, _ = update_skill_state(skill_state, active, grades, cfg, claimed_in_cv=True)
    replayed_beta, replayed_seen = replay_skill_beta(
        updated.evidences, claimed_in_cv=True, config=cfg
    )
    assert replayed_beta == updated.beta
    assert replayed_seen == updated.seen_chunk_ids


@pytest.mark.asyncio
async def test_a9_missing_to_covered_raises_mean_report_once_and_proto_roundtrip() -> None:
    """missing -> covered on follow-up raises Beta mean, deduplicates report, survives proto."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-1", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])
    reranker = _ScoreMapReranker(
        lambda q, c: 0.72 if "multiprocessing" in q and c.chunk_id == "probe-1" else 0.02
    )

    state = await init_session(session_id="s-a9-1", profile=_profile(), card_picker=bank)
    step_ms: dict[str, int] = {}
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.COVERED, "gil"),
            NuggetGrade("n-2", NuggetLabel.MISSING, ""),
        ),
        reranker=reranker,
        step_ms=step_ms,
    )
    assert t1.action == PolicyAction.PROBE
    assert t1.state.current_card is not None
    assert t1.state.current_card.card_id == "probe-1"
    assert t1.state.current_card.target_nugget_id == "n-2"
    assert len(t1.state.current_card.nuggets) == 1
    assert t1.state.current_card.nuggets[0].nugget_id == "n-2"
    assert "follow_up" in step_ms

    mean_before = t1.state.skill_states["python"].beta.mean

    # Answer follow-up with COVERED -> replaces MISSING, raises mean, no second follow-up.
    t2 = await apply_turn_policy(
        state=t1.state,
        card_picker=bank,
        grades=(NuggetGrade("n-2", NuggetLabel.COVERED, "uses processes"),),
        reranker=reranker,
    )
    skill_after = t2.state.skill_states["python"]
    assert skill_after.beta.mean > mean_before
    assert [ev.nugget_id for ev in skill_after.evidences].count("n-2") == 1
    assert any(
        ev.nugget_id == "n-2" and ev.label == NuggetLabel.COVERED
        for ev in skill_after.evidences
    )
    assert t2.action not in (PolicyAction.PROBE, PolicyAction.DIAGNOSE)

    # Report lists n-2 as covered once (not in gaps).
    report = build_report(t2.state)
    py_report = report.skill_reports[0]
    n2_evs = [ev for ev in py_report.nuggets if ev.nugget_id == "n-2"]
    assert len(n2_evs) == 1
    assert n2_evs[0].label == NuggetLabel.COVERED

    # Protobuf round-trip preserves replaced state cleanly.
    pb = session_state_to_proto(t2.state)
    restored = session_state_from_proto(pb)
    assert restored.skill_states["python"].beta == skill_after.beta
    assert restored.skill_states["python"].evidences == skill_after.evidences
    assert restored.skill_states["python"].seen_chunk_ids == skill_after.seen_chunk_ids


@pytest.mark.asyncio
async def test_a9_partial_to_missing_keeps_old_result_and_returns_new_turn_evidence() -> None:
    """partial -> missing on follow-up keeps old evidence and Beta; turn_evidences has new grade."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-1", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])
    reranker = _ScoreMapReranker(lambda _q, _c: 0.65)

    state = await init_session(session_id="s-a9-2", profile=_profile(), card_picker=bank)
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.COVERED, "gil"),
            NuggetGrade("n-2", NuggetLabel.PARTIAL, "mentions threads"),
        ),
        reranker=reranker,
    )
    assert t1.action == PolicyAction.PROBE
    beta_before = t1.state.skill_states["python"].beta

    t2 = await apply_turn_policy(
        state=t1.state,
        card_picker=bank,
        grades=(NuggetGrade("n-2", NuggetLabel.MISSING, ""),),
        reranker=reranker,
    )
    skill_after = t2.state.skill_states["python"]
    assert skill_after.beta == beta_before
    n2_ev = next(ev for ev in skill_after.evidences if ev.nugget_id == "n-2")
    assert n2_ev.label == NuggetLabel.PARTIAL
    assert len(t2.turn_evidences) == 1
    assert t2.turn_evidences[0].label == NuggetLabel.MISSING
    # No second follow-up even though follow-up returned MISSING.
    assert t2.action not in (PolicyAction.PROBE, PolicyAction.DIAGNOSE)


@pytest.mark.asyncio
async def test_a9_contradicted_on_follow_up_lowers_mean() -> None:
    """contradicted on follow-up replaces earlier evidence at old position and lowers Beta mean."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-1", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])
    reranker = _ScoreMapReranker(lambda _q, _c: 0.65)

    state = await init_session(session_id="s-a9-3", profile=_profile(), card_picker=bank)
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.COVERED, "gil"),
            NuggetGrade("n-2", NuggetLabel.PARTIAL, "maybe"),
        ),
        reranker=reranker,
    )
    mean_before = t1.state.skill_states["python"].beta.mean

    t2 = await apply_turn_policy(
        state=t1.state,
        card_picker=bank,
        grades=(NuggetGrade("n-2", NuggetLabel.CONTRADICTED, "wrong claim"),),
        reranker=reranker,
    )
    skill_after = t2.state.skill_states["python"]
    assert skill_after.beta.mean < mean_before
    assert [ev.nugget_id for ev in skill_after.evidences] == ["n-1", "n-2"]
    assert skill_after.evidences[1].label == NuggetLabel.CONTRADICTED


@pytest.mark.asyncio
async def test_a9_shared_chunk_replacement_in_place_raises_mean() -> None:
    """When two nuggets share a chunk, improved follow-up moves to front so it raises Beta mean."""
    shared_nuggets = (
        Nugget("n-1", "main-1", "Point A", NuggetImportance.CORE, ("ch-shared",)),
        Nugget("n-2", "main-1", "Point B", NuggetImportance.CORE, ("ch-shared",)),
    )
    main1 = _main_card("main-1", nuggets=shared_nuggets)
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-1", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])
    reranker = _ScoreMapReranker(lambda q, _c: 0.70 if q == "Point B" else 0.05)

    state = await init_session(session_id="s-a9-shared", profile=_profile(), card_picker=bank)
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.MISSING, ""),
            NuggetGrade("n-2", NuggetLabel.MISSING, ""),
        ),
        reranker=reranker,
    )
    assert t1.action == PolicyAction.PROBE
    assert t1.state.current_card is not None
    assert t1.state.current_card.target_nugget_id == "n-2"
    mean_before = t1.state.skill_states["python"].beta.mean

    t2 = await apply_turn_policy(
        state=t1.state,
        card_picker=bank,
        grades=(NuggetGrade("n-2", NuggetLabel.COVERED, "clear explanation"),),
        reranker=reranker,
    )
    skill_after = t2.state.skill_states["python"]
    assert skill_after.beta.mean > mean_before
    assert skill_after.evidences[1].nugget_id == "n-2"
    assert skill_after.evidences[1].label == NuggetLabel.COVERED


@pytest.mark.asyncio
async def test_a9_matcher_below_threshold_falls_back_to_advance() -> None:
    """When best follow-up match scores < 0.30, fall back to ADVANCE."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-1", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])
    reranker = _ScoreMapReranker(lambda _q, _c: 0.29)

    state = await init_session(session_id="s-a9-low", profile=_profile(), card_picker=bank)
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.COVERED, "gil"),
            NuggetGrade("n-2", NuggetLabel.MISSING, ""),
        ),
        reranker=reranker,
    )
    assert t1.action == PolicyAction.ADVANCE
    assert t1.state.current_card is not None
    assert t1.state.current_card.card_id == "main-2"


@pytest.mark.asyncio
async def test_a9_follow_up_never_from_another_parent() -> None:
    """Follow-up cards belonging to a different parent_card_id are never selected."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    other_probe = _follow_up_card("probe-other", parent_card_id="main-2", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, other_probe])
    reranker = _ScoreMapReranker(lambda _q, _c: 0.95)

    state = await init_session(session_id="s-a9-parent", profile=_profile(), card_picker=bank)
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.COVERED, "gil"),
            NuggetGrade("n-2", NuggetLabel.MISSING, ""),
        ),
        reranker=reranker,
    )
    assert t1.action == PolicyAction.ADVANCE
    assert t1.state.current_card is not None
    assert t1.state.current_card.card_id == "main-2"
    assert reranker.calls == []


@pytest.mark.asyncio
async def test_a9_guard_block_on_follow_up_leaves_beta_unchanged() -> None:
    """2nd consecutive guard block on a follow-up keeps old evidence and Beta unchanged."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-1", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])
    reranker = _ScoreMapReranker(lambda _q, _c: 0.70)

    state = await init_session(session_id="s-a9-guard", profile=_profile(), card_picker=bank)
    t1 = await apply_turn_policy(
        state=state,
        card_picker=bank,
        grades=(
            NuggetGrade("n-1", NuggetLabel.COVERED, "gil"),
            NuggetGrade("n-2", NuggetLabel.PARTIAL, "partial"),
        ),
        reranker=reranker,
    )
    assert t1.action == PolicyAction.PROBE
    beta_before = t1.state.skill_states["python"].beta
    turns_before = t1.state.total_turns

    # 1st guard block -> REPEAT
    g1 = await apply_turn_policy(
        state=t1.state, card_picker=bank, guard_blocked=True, reranker=reranker
    )
    assert g1.action == PolicyAction.REPEAT
    assert g1.state.skill_states["python"].beta == beta_before

    # 2nd consecutive guard block -> moves on, increments turns, leaves Beta & evidence unchanged
    g2 = await apply_turn_policy(
        state=g1.state, card_picker=bank, guard_blocked=True, reranker=reranker
    )
    assert g2.state.skill_states["python"].beta == beta_before
    assert g2.state.total_turns == turns_before + 1
    n2_ev = next(ev for ev in g2.state.skill_states["python"].evidences if ev.nugget_id == "n-2")
    assert n2_ev.label == NuggetLabel.PARTIAL


@pytest.mark.asyncio
async def test_a9_in_progress_nuggetless_follow_up_does_not_crash() -> None:
    """In-progress session with a nuggetless follow-up active card completes turn cleanly."""
    main1 = _main_card("main-1")
    main2 = _main_card(
        "main-2",
        nuggets=(Nugget("n-9", "main-2", "Other", NuggetImportance.CORE, ("ch-9",)),),
    )
    probe = _follow_up_card("probe-legacy", parent_card_id="main-1", kind=CardKind.PROBE)
    bank = InMemoryCardBank([main1, main2, probe])

    state = await init_session(session_id="s-a9-legacy", profile=_profile(), card_picker=bank)
    legacy_state = replace(
        state,
        current_card=snapshot_card(probe, "python", target_nugget_id="n-2"),
    )
    res = await apply_turn_policy(state=legacy_state, card_picker=bank, grades=())
    assert res.turn_evidences == ()
    assert res.state.total_turns == 1
    assert res.action == PolicyAction.ADVANCE


@pytest.mark.asyncio
async def test_j5_old_serialized_state_with_seen_chunk_ids_still_loads() -> None:
    """Proto state saved by the previous version (with seen_chunk_ids) still round-trips."""
    bank = InMemoryCardBank([_main_card("main-1")])
    old_state = await init_session(session_id="s-j5-old", profile=_profile(), card_picker=bank)
    old_skill = replace(
        old_state.skill_states["python"],
        seen_chunk_ids=("ch-1", "ch-2"),
    )
    old_state = replace(old_state, skill_states={"python": old_skill})

    proto_msg = session_state_to_proto(old_state)
    raw_bytes = proto_msg.SerializeToString()
    restored = session_state_from_proto(type(proto_msg).FromString(raw_bytes))
    assert restored.skill_states["python"].seen_chunk_ids == ("ch-1", "ch-2")
