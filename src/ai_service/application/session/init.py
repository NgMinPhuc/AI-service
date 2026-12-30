"""Session initialization use case (POLICY.md §1, at most one planning step with a model)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from ai_service.application.session.question_plan import plan_questions
from ai_service.domain.policy import (
    CandidateProfile,
    CardPicker,
    PolicyAction,
    PolicyConfig,
    SessionState,
    init_session_state,
    snapshot_card,
)
from ai_service.domain.policy.picker import pick_opening_card
from ai_service.domain.ports import LLMClient


async def init_session(
    *,
    session_id: str,
    profile: CandidateProfile,
    card_picker: CardPicker,
    previously_asked_card_ids: Sequence[str] = (),
    max_turns: int | None = None,
    config: PolicyConfig | None = None,
    llm_client: LLMClient | None = None,
    plan_model_id: str = "",
) -> SessionState:
    """Initialize a new interview session and pick the opening MAIN card.

    Skills in `profile.jd_skills` that have no non-rejected cards in `card_picker`
    are placed into `out_of_kb_skill_ids` and excluded from `skill_queue`.
    """
    cfg = config or PolicyConfig()
    jd_skill_ids = [s.skill_id for s in profile.jd_skills if s.skill_id]
    available = await card_picker.available_skills(jd_skill_ids)

    state = init_session_state(
        session_id=session_id,
        profile=profile,
        available_skills=available,
        previously_asked_card_ids=previously_asked_card_ids,
        max_turns=max_turns,
        config=cfg,
    )

    if state.session_finished or not state.skill_queue:
        return state

    state = await plan_questions(
        state, card_picker=card_picker, llm_client=llm_client, model_id=plan_model_id
    )

    # Find the first skill in queue that has a pickable card (prefer MAIN, fallback any kind).
    for idx, skill_id in enumerate(state.skill_queue):
        skill_state = state.skill_states[skill_id]
        card = await pick_opening_card(
            card_picker,
            skill_index=idx,
            skill_id=skill_id,
            difficulty=skill_state.current_difficulty,
            planned_card_ids=state.planned_card_ids,
            exclude_ids=state.asked_card_ids,
            prior_exclude_ids=state.prior_asked_card_ids,
        )
        if card is not None:
            active = snapshot_card(card, skill_id)
            asked = state.asked_card_ids
            if card.card_id not in asked:
                asked = asked + (card.card_id,)
            return replace(
                state,
                current_skill_index=idx,
                current_card=active,
                asked_card_ids=asked,
                last_action=PolicyAction.ADVANCE,
            )

    return replace(
        state,
        session_finished=True,
        last_action=PolicyAction.END_SESSION,
    )
