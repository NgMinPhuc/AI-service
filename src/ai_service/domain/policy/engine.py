"""Pure-stdlib interview policy engine (POLICY.md §1–§3)."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace

from ai_service.domain.models import Card, CardKind, NuggetImportance
from ai_service.domain.policy.beta import initial_beta, update_skill_state
from ai_service.domain.policy.config import PolicyConfig
from ai_service.domain.policy.models import (
    ActiveCardState,
    CandidateProfile,
    CardNuggetSnapshot,
    JdSkill,
    NuggetEvidence,
    NuggetGrade,
    NuggetLabel,
    PolicyAction,
    SessionState,
    SkillLevel,
    SkillState,
)


def effective_level_for_skill(profile: CandidateProfile, skill_id: str) -> SkillLevel:
    """Return the JD skill's required_level if set, otherwise profile.target_level."""
    for jd_skill in profile.jd_skills:
        if jd_skill.skill_id == skill_id and jd_skill.required_level != SkillLevel.UNSPECIFIED:
            return jd_skill.required_level
    return profile.target_level


def advance_difficulty(
    current_difficulty: int,
    level: SkillLevel,
    config: PolicyConfig | None = None,
) -> int:
    """Increase difficulty by +1 clamped within the JD difficulty range."""
    cfg = config or PolicyConfig()
    lo, hi = cfg.difficulty_range(level)
    return min(hi, max(lo, current_difficulty + 1))


def rank_skills(
    profile: CandidateProfile,
    available_skills: Collection[str],
    config: PolicyConfig | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split JD skills into ranked in-KB queue and out-of-KB list (POLICY.md §1).

    Sort order for in-KB skills:
      1. Gap skills first (in `gap_skill_ids` or not in `cv_skill_ids`)
      2. JD weight descending
      3. Initial Beta variance (uncertainty) descending
      4. Original JD order (deterministic tie-breaker)
    """
    cfg = config or PolicyConfig()
    cv_set = set(profile.cv_skill_ids)
    gap_set = set(profile.gap_skill_ids)
    avail_set = set(available_skills)

    seen: set[str] = set()
    in_kb: list[tuple[int, JdSkill]] = []
    out_of_kb: list[str] = []

    for idx, jd_skill in enumerate(profile.jd_skills):
        sid = jd_skill.skill_id
        if not sid or sid in seen:
            continue
        seen.add(sid)
        if sid not in avail_set:
            out_of_kb.append(sid)
        else:
            in_kb.append((idx, jd_skill))

    def _sort_key(item: tuple[int, JdSkill]) -> tuple[int, float, float, int]:
        idx, jd_skill = item
        claimed = jd_skill.skill_id in cv_set
        is_gap = (jd_skill.skill_id in gap_set) or (not claimed)
        variance = initial_beta(claimed, cfg).variance
        return (0 if is_gap else 1, -jd_skill.weight, -variance, idx)

    in_kb.sort(key=_sort_key)
    return tuple(jd_skill.skill_id for _, jd_skill in in_kb), tuple(out_of_kb)


def init_session_state(
    session_id: str,
    profile: CandidateProfile,
    available_skills: Collection[str],
    *,
    previously_asked_card_ids: Sequence[str] = (),
    max_turns: int | None = None,
    config: PolicyConfig | None = None,
) -> SessionState:
    """Initialize SessionState from CandidateProfile and available KB skills (POLICY.md §1)."""
    cfg = config or PolicyConfig()
    effective_max_turns = (
        max_turns if (max_turns is not None and max_turns > 0) else cfg.default_max_turns
    )
    skill_queue, out_of_kb = rank_skills(profile, available_skills, cfg)
    cv_set = set(profile.cv_skill_ids)

    skill_states: dict[str, SkillState] = {}
    for sid in skill_queue:
        claimed = sid in cv_set
        level = effective_level_for_skill(profile, sid)
        lo_diff, _ = cfg.difficulty_range(level)
        skill_states[sid] = SkillState(
            skill_id=sid,
            beta=initial_beta(claimed, cfg),
            turns_asked=0,
            current_difficulty=lo_diff,
        )

    # Deduplicate previously_asked_card_ids while preserving order.
    dedup_prior: list[str] = []
    seen_prior: set[str] = set()
    for cid in previously_asked_card_ids:
        if cid and cid not in seen_prior:
            seen_prior.add(cid)
            dedup_prior.append(cid)

    finished = len(skill_queue) == 0
    return SessionState(
        schema_version=cfg.schema_version,
        session_id=session_id,
        profile=profile,
        skill_queue=skill_queue,
        current_skill_index=0,
        out_of_kb_skill_ids=out_of_kb,
        skill_states=skill_states,
        current_card=None,
        total_turns=0,
        max_turns=effective_max_turns,
        consecutive_guard_blocks=0,
        asked_card_ids=(),
        prior_asked_card_ids=tuple(dedup_prior),
        session_finished=finished,
        last_action=PolicyAction.END_SESSION if finished else PolicyAction.UNSPECIFIED,
    )


def snapshot_card(
    card: Card,
    skill_id: str,
    *,
    lead_in_text: str = "",
    cv_passage_id: str = "",
    target_nugget_id: str = "",
) -> ActiveCardState:
    """Snapshot a Card and its nuggets into ActiveCardState.

    Snapshots ensure an active card continues smoothly even if rejected mid-session.
    """
    nuggets = tuple(
        CardNuggetSnapshot(
            nugget_id=n.nugget_id,
            text=n.text,
            importance=n.importance,
            chunk_ids=n.chunk_ids,
        )
        for n in card.nuggets
    )
    return ActiveCardState(
        card_id=card.card_id,
        skill_id=skill_id,
        kind=card.kind,
        difficulty=card.difficulty,
        question_text=card.question_text,
        lead_in_text=lead_in_text,
        cv_passage_id=cv_passage_id,
        nuggets=nuggets,
        target_nugget_id=target_nugget_id,
    )


def skill_turn_cap(state: SessionState, config: PolicyConfig | None = None) -> int:
    """Return the turns allowed per skill (POLICY.md §3).

    A short session spreads its turns over the queued skills, with at least a main question and
    a follow-up each. With few skills the cap grows so the session can still use every turn.
    A single-skill session may spend all its turns on that skill.
    """
    cfg = config or PolicyConfig()
    if len(state.skill_queue) == 1:
        return max(1, state.max_turns)
    if state.max_turns > cfg.short_session_max_turns or not state.skill_queue:
        return cfg.max_turns_per_skill
    fair_share = -(-state.max_turns // len(state.skill_queue))
    return max(cfg.short_session_min_turns_per_skill, fair_share)


def decide_next_action(
    state: SessionState,
    turn_evidences: Sequence[NuggetEvidence],
    config: PolicyConfig | None = None,
) -> tuple[PolicyAction, str | None]:
    """Choose the next policy action in strict POLICY.md §3 order.

    Returns `(action, target_nugget_id)`:
      - Session end if `total_turns >= max_turns` or no remaining skills.
      - Short session, cap reached and another skill queued -> `SWITCH_SKILL`
      - 1. Core nugget `CONTRADICTED` -> `DIAGNOSE`
      - 2. Core nugget `MISSING` or `PARTIAL` -> `PROBE`
      - 3. Otherwise (no diagnose/probe pending):
          - `SWITCH_SKILL` (or `END_SESSION` if last skill) if `variance < threshold`
            or `turns_asked >= skill_turn_cap(state)`. A single-skill session ignores the
            variance: there is nothing to switch to, and the user chose the number of turns.
          - Else -> `ADVANCE`.
    """
    cfg = config or PolicyConfig()

    if state.total_turns >= state.max_turns:
        return PolicyAction.END_SESSION, None

    current_skill_id = state.current_skill_id
    if current_skill_id is None:
        return PolicyAction.END_SESSION, None

    skill_state = state.skill_states.get(current_skill_id)
    if skill_state is None:
        return PolicyAction.END_SESSION, None

    turn_cap = skill_turn_cap(state, cfg)
    has_next_skill = state.current_skill_index + 1 < len(state.skill_queue)
    # In a short session the cap also stops follow-ups, so the next skill gets its turn.
    if (
        state.max_turns <= cfg.short_session_max_turns
        and has_next_skill
        and skill_state.turns_asked >= turn_cap
    ):
        return PolicyAction.SWITCH_SKILL, None

    # At most one follow-up per main card: skip PROBE/DIAGNOSE after a follow-up turn.
    is_follow_up = state.current_card is not None and state.current_card.kind in (
        CardKind.PROBE,
        CardKind.DIAGNOSE,
    )
    if not is_follow_up:
        # 1. Core contradicted -> diagnose
        for ev in turn_evidences:
            if ev.importance == NuggetImportance.CORE and ev.label == NuggetLabel.CONTRADICTED:
                return PolicyAction.DIAGNOSE, ev.nugget_id

        # 2. Core missing or partial -> probe
        for ev in turn_evidences:
            if ev.importance == NuggetImportance.CORE and ev.label in (
                NuggetLabel.MISSING,
                NuggetLabel.PARTIAL,
            ):
                return PolicyAction.PROBE, ev.nugget_id

    # 3. Switch skill when Var < threshold or T_max reached (only if no diagnose/probe pending)
    should_switch = (
        len(state.skill_queue) > 1 and skill_state.beta.variance < cfg.variance_threshold
    ) or skill_state.turns_asked >= turn_cap
    if should_switch:
        if not has_next_skill:
            return PolicyAction.END_SESSION, None
        return PolicyAction.SWITCH_SKILL, None

    # 4. Otherwise -> advance
    return PolicyAction.ADVANCE, None


def apply_guard_block(
    state: SessionState,
    config: PolicyConfig | None = None,
) -> tuple[SessionState, PolicyAction, str | None, tuple[NuggetEvidence, ...]]:
    """Handle an off-topic or G1-blocked turn (POLICY.md §2).

    - 1st consecutive block: Beta unchanged, turn count unchanged, action = REPEAT (same card).
    - 2nd consecutive block: all nuggets of current card marked `MISSING`, Beta updated,
      turn count incremented, consecutive counter reset, then normal action selection proceeds.
    """
    cfg = config or PolicyConfig()
    blocks = state.consecutive_guard_blocks + 1

    if blocks < cfg.max_consecutive_guard_blocks or state.current_card is None:
        new_state = replace(
            state,
            consecutive_guard_blocks=blocks,
            last_action=PolicyAction.REPEAT,
        )
        return new_state, PolicyAction.REPEAT, None, ()

    # Reached max consecutive blocks: mark all nuggets of active card as MISSING and move on.
    card = state.current_card
    skill_id = card.skill_id
    skill_state = state.skill_states[skill_id]

    missing_grades = tuple(
        NuggetGrade(nugget_id=n.nugget_id, label=NuggetLabel.MISSING)
        for n in card.nuggets
    )
    updated_skill, evidences = update_skill_state(
        skill_state,
        card,
        missing_grades,
        cfg,
        claimed_in_cv=(skill_id in state.profile.cv_skill_ids),
        guard_blocked=True,
    )
    updated_skill = replace(updated_skill, turns_asked=updated_skill.turns_asked + 1)

    new_skill_states = dict(state.skill_states)
    new_skill_states[skill_id] = updated_skill

    progressed = replace(
        state,
        skill_states=new_skill_states,
        total_turns=state.total_turns + 1,
        consecutive_guard_blocks=0,
    )
    action, target_nugget_id = decide_next_action(progressed, evidences, cfg)
    progressed = replace(
        progressed,
        last_action=action,
        session_finished=(action == PolicyAction.END_SESSION),
    )
    return progressed, action, target_nugget_id, evidences
