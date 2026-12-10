"""Policy turn orchestration: Beta update, guard path, action & card selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from ai_service.domain.models import Card, CardKind
from ai_service.domain.policy import (
    CardPicker,
    NuggetEvidence,
    NuggetGrade,
    PolicyAction,
    PolicyConfig,
    SessionState,
    advance_difficulty,
    apply_guard_block,
    decide_next_action,
    effective_level_for_skill,
    snapshot_card,
    update_skill_state,
)


@dataclass(frozen=True)
class PolicyTurnResult:
    """Outcome of a single policy step."""

    state: SessionState
    action: PolicyAction
    turn_evidences: tuple[NuggetEvidence, ...]
    next_card: Card | None = None


async def apply_turn_policy(
    *,
    state: SessionState,
    card_picker: CardPicker,
    grades: Sequence[NuggetGrade] = (),
    guard_blocked: bool = False,
    config: PolicyConfig | None = None,
) -> PolicyTurnResult:
    """Advance session state by one turn (zero LLM calls).

    - If `guard_blocked` (off_topic or G1 block): runs the guard path (POLICY.md §2).
      1st block -> REPEAT same card without changing Beta or turn count.
      2nd consecutive block -> marks all active card nuggets MISSING and advances.
    - Otherwise: updates Beta, increments turn counters, picks next action & card.
    """
    cfg = config or PolicyConfig()

    if state.session_finished or state.current_card is None:
        finished = replace(
            state,
            session_finished=True,
            last_action=PolicyAction.END_SESSION,
        )
        return PolicyTurnResult(
            state=finished,
            action=PolicyAction.END_SESSION,
            turn_evidences=(),
        )

    if guard_blocked:
        progressed, action, target_nugget_id, evidences = apply_guard_block(state, cfg)
        if action == PolicyAction.REPEAT:
            return PolicyTurnResult(
                state=progressed,
                action=PolicyAction.REPEAT,
                turn_evidences=(),
            )
    else:
        card = state.current_card
        skill_id = card.skill_id
        skill_state = state.skill_states[skill_id]
        updated_skill, evidences = update_skill_state(skill_state, card, grades, cfg)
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

    if action == PolicyAction.END_SESSION:
        final_state = replace(
            progressed,
            current_card=None,
            session_finished=True,
            last_action=PolicyAction.END_SESSION,
        )
        return PolicyTurnResult(
            state=final_state,
            action=PolicyAction.END_SESSION,
            turn_evidences=evidences,
        )

    return await _select_next_card(
        state=progressed,
        action=action,
        target_nugget_id=target_nugget_id,
        evidences=evidences,
        card_picker=card_picker,
        config=cfg,
    )


async def _select_next_card(
    *,
    state: SessionState,
    action: PolicyAction,
    target_nugget_id: str | None,
    evidences: tuple[NuggetEvidence, ...],
    card_picker: CardPicker,
    config: PolicyConfig,
) -> PolicyTurnResult:
    """Resolve the next card for DIAGNOSE / PROBE / ADVANCE / SWITCH_SKILL with fallbacks."""
    current_skill_id = state.current_skill_id
    parent_card_id = state.current_card.card_id if state.current_card else None

    if action in (PolicyAction.DIAGNOSE, PolicyAction.PROBE) and current_skill_id is not None:
        kind = CardKind.DIAGNOSE if action == PolicyAction.DIAGNOSE else CardKind.PROBE
        skill_state = state.skill_states[current_skill_id]
        picked = await card_picker.pick(
            skill_id=current_skill_id,
            kind=kind,
            difficulty=skill_state.current_difficulty,
            exclude_ids=state.asked_card_ids,
            prior_exclude_ids=state.prior_asked_card_ids,
            parent_card_id=parent_card_id,
            target_nugget_id=target_nugget_id,
        )
        if picked is not None:
            return _commit_picked_card(
                state=state,
                skill_index=state.current_skill_index,
                skill_id=current_skill_id,
                card=picked,
                action=action,
                target_nugget_id=target_nugget_id or "",
                evidences=evidences,
            )
        # No diagnose/probe card available -> fall back to ADVANCE on the same skill.
        action = PolicyAction.ADVANCE

    if action == PolicyAction.ADVANCE and current_skill_id is not None:
        skill_state = state.skill_states[current_skill_id]
        level = effective_level_for_skill(state.profile, current_skill_id)
        next_diff = advance_difficulty(skill_state.current_difficulty, level, config)
        picked = await card_picker.pick(
            skill_id=current_skill_id,
            kind=CardKind.MAIN,
            difficulty=next_diff,
            exclude_ids=state.asked_card_ids,
            prior_exclude_ids=state.prior_asked_card_ids,
        )
        if picked is not None:
            new_skill_states = dict(state.skill_states)
            new_skill_states[current_skill_id] = replace(
                skill_state, current_difficulty=next_diff
            )
            updated_state = replace(state, skill_states=new_skill_states)
            return _commit_picked_card(
                state=updated_state,
                skill_index=state.current_skill_index,
                skill_id=current_skill_id,
                card=picked,
                action=PolicyAction.ADVANCE,
                target_nugget_id="",
                evidences=evidences,
            )
        # Exhausted cards for current skill -> SWITCH_SKILL.
        action = PolicyAction.SWITCH_SKILL

    # SWITCH_SKILL: advance through remaining skills in queue until a card is found.
    for next_idx in range(state.current_skill_index + 1, len(state.skill_queue)):
        next_skill_id = state.skill_queue[next_idx]
        next_skill_state = state.skill_states[next_skill_id]
        picked = await card_picker.pick(
            skill_id=next_skill_id,
            kind=CardKind.MAIN,
            difficulty=next_skill_state.current_difficulty,
            exclude_ids=state.asked_card_ids,
            prior_exclude_ids=state.prior_asked_card_ids,
        )
        if picked is not None:
            return _commit_picked_card(
                state=state,
                skill_index=next_idx,
                skill_id=next_skill_id,
                card=picked,
                action=PolicyAction.SWITCH_SKILL,
                target_nugget_id="",
                evidences=evidences,
            )

    # No remaining skills with cards -> END_SESSION.
    final_state = replace(
        state,
        current_card=None,
        session_finished=True,
        last_action=PolicyAction.END_SESSION,
    )
    return PolicyTurnResult(
        state=final_state,
        action=PolicyAction.END_SESSION,
        turn_evidences=evidences,
    )


def _commit_picked_card(
    *,
    state: SessionState,
    skill_index: int,
    skill_id: str,
    card: Card,
    action: PolicyAction,
    target_nugget_id: str,
    evidences: tuple[NuggetEvidence, ...],
) -> PolicyTurnResult:
    active = snapshot_card(card, skill_id, target_nugget_id=target_nugget_id)
    asked = state.asked_card_ids
    if card.card_id not in asked:
        asked = asked + (card.card_id,)
    next_state = replace(
        state,
        current_skill_index=skill_index,
        current_card=active,
        asked_card_ids=asked,
        last_action=action,
        session_finished=False,
    )
    return PolicyTurnResult(
        state=next_state,
        action=action,
        turn_evidences=evidences,
        next_card=card,
    )
