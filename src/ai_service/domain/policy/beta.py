"""Beta posterior update rules (POLICY.md §2, pure stdlib)."""

from __future__ import annotations

from collections.abc import Sequence

from ai_service.domain.models import CardKind, NuggetImportance
from ai_service.domain.policy.config import PolicyConfig
from ai_service.domain.policy.models import (
    ActiveCardState,
    BetaParams,
    CardNuggetSnapshot,
    NuggetEvidence,
    NuggetGrade,
    NuggetLabel,
    SkillState,
)


def initial_beta(claimed_in_cv: bool, config: PolicyConfig | None = None) -> BetaParams:
    """Return Beta prior: (2, 1) if claimed in CV, (1, 1) otherwise."""
    cfg = config or PolicyConfig()
    alpha, beta = cfg.prior_claimed if claimed_in_cv else cfg.prior_unclaimed
    return BetaParams(alpha=alpha, beta=beta)


def nugget_weight(importance: NuggetImportance, config: PolicyConfig | None = None) -> float:
    """Return weight w: 1.0 for core, 0.5 for detail."""
    cfg = config or PolicyConfig()
    if importance == NuggetImportance.CORE:
        return cfg.core_weight
    return cfg.detail_weight


def apply_nugget_label(
    beta: BetaParams,
    importance: NuggetImportance,
    label: NuggetLabel,
    config: PolicyConfig | None = None,
) -> BetaParams:
    """Apply a single nugget label update to Beta(alpha, beta).

    Table (POLICY.md §2):
      - covered         -> alpha += w
      - partial         -> alpha += w/2, beta += w/2
      - missing         -> beta += w
      - contradicted    -> beta += 1.5 * w
      - out_of_evidence -> unchanged
    """
    cfg = config or PolicyConfig()
    w = nugget_weight(importance, cfg)
    if label == NuggetLabel.COVERED:
        return BetaParams(alpha=beta.alpha + w, beta=beta.beta)
    if label == NuggetLabel.PARTIAL:
        return BetaParams(alpha=beta.alpha + w / 2.0, beta=beta.beta + w / 2.0)
    if label == NuggetLabel.MISSING:
        return BetaParams(alpha=beta.alpha, beta=beta.beta + w)
    if label == NuggetLabel.CONTRADICTED:
        return BetaParams(alpha=beta.alpha, beta=beta.beta + cfg.contradicted_multiplier * w)
    if label == NuggetLabel.OUT_OF_EVIDENCE:
        return beta
    return beta


def _dedup_extend(existing: tuple[str, ...], additions: Sequence[str]) -> tuple[str, ...]:
    seen = set(existing)
    out = list(existing)
    for item in additions:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return tuple(out)


_IMPROVEMENT_RANK: dict[NuggetLabel, int] = {
    NuggetLabel.CONTRADICTED: -1,
    NuggetLabel.MISSING: 0,
    NuggetLabel.PARTIAL: 1,
    NuggetLabel.COVERED: 2,
}


def _should_replace_evidence(old_label: NuggetLabel, new_label: NuggetLabel) -> bool:
    """Return True if a follow-up grade should replace an existing evidence."""
    if new_label == NuggetLabel.OUT_OF_EVIDENCE:
        return False
    if new_label == NuggetLabel.CONTRADICTED:
        return True
    old_rank = _IMPROVEMENT_RANK.get(old_label)
    new_rank = _IMPROVEMENT_RANK.get(new_label)
    if old_rank is None or new_rank is None:
        return False
    return new_rank > old_rank


def _apply_evidence_step(
    beta: BetaParams,
    seen_chunks: set[str],
    seen_order: list[str],
    *,
    importance: NuggetImportance,
    label: NuggetLabel,
    chunk_ids: tuple[str, ...],
    config: PolicyConfig,
) -> BetaParams:
    """Apply one nugget's Beta update with per-skill chunk deduplication."""
    if label == NuggetLabel.OUT_OF_EVIDENCE:
        return beta
    has_chunks = len(chunk_ids) > 0
    unseen_chunks = [c for c in chunk_ids if c not in seen_chunks]
    if (not has_chunks) or (len(unseen_chunks) > 0):
        beta = apply_nugget_label(beta, importance, label, config)
        for chunk_id in unseen_chunks:
            seen_chunks.add(chunk_id)
            seen_order.append(chunk_id)
    return beta


def replay_skill_beta(
    evidences: Sequence[NuggetEvidence],
    *,
    claimed_in_cv: bool,
    config: PolicyConfig | None = None,
) -> tuple[BetaParams, tuple[str, ...]]:
    """Recompute Beta and seen_chunk_ids by replaying all evidences from the prior."""
    cfg = config or PolicyConfig()
    beta = initial_beta(claimed_in_cv, cfg)
    seen_chunks: set[str] = set()
    seen_order: list[str] = []
    for ev in evidences:
        beta = _apply_evidence_step(
            beta,
            seen_chunks,
            seen_order,
            importance=ev.importance,
            label=ev.label,
            chunk_ids=ev.chunk_ids,
            config=cfg,
        )
    return beta, tuple(seen_order)


def update_skill_state(
    skill_state: SkillState,
    active_card: ActiveCardState,
    grades: Sequence[NuggetGrade],
    config: PolicyConfig | None = None,
    *,
    claimed_in_cv: bool = False,
    guard_blocked: bool = False,
) -> tuple[SkillState, tuple[NuggetEvidence, ...]]:
    """Update a skill's Beta posterior, seen_chunk_ids, evidences, and study_chunk_ids.

    Chunk deduplication rule (POLICY.md §2):
      - Each evidence chunk is counted at most once per skill (`seen_chunk_ids`).
      - If a nugget has chunk_ids and all of them have already been seen for this skill,
        its Beta update is skipped (evidence is still recorded for reporting).
      - `out_of_evidence` never changes Beta; its chunks are recorded in `study_chunk_ids`.

    Follow-up replacement rule (A9):
      - When `active_card` is a follow-up (PROBE/DIAGNOSE) and `skill_state.evidences`
        already holds that `nugget_id`, an improved label or `contradicted` replaces the
        earlier evidence and replays Beta from the prior. Equal/worse labels, guard blocks,
        and `out_of_evidence` keep the old evidence and Beta unchanged.
    """
    cfg = config or PolicyConfig()
    nugget_by_id: dict[str, CardNuggetSnapshot] = {n.nugget_id: n for n in active_card.nuggets}
    is_follow_up = active_card.kind in (CardKind.PROBE, CardKind.DIAGNOSE)

    beta = skill_state.beta
    seen_chunks = set(skill_state.seen_chunk_ids)
    seen_order = list(skill_state.seen_chunk_ids)
    study_chunks = skill_state.study_chunk_ids
    evidences_list = list(skill_state.evidences)
    new_evidences: list[NuggetEvidence] = []

    for grade in grades:
        snap = nugget_by_id.get(grade.nugget_id)
        if snap is None:
            continue

        ev_chunks = (
            (grade.out_of_evidence_chunk_ids or snap.chunk_ids)
            if grade.label == NuggetLabel.OUT_OF_EVIDENCE
            else snap.chunk_ids
        )
        new_ev = NuggetEvidence(
            skill_id=skill_state.skill_id,
            nugget_id=snap.nugget_id,
            nugget_text=snap.text,
            importance=snap.importance,
            label=grade.label,
            quote=grade.quote,
            card_id=active_card.card_id,
            chunk_ids=ev_chunks,
        )
        new_evidences.append(new_ev)

        existing_idx: int | None = None
        if is_follow_up:
            for idx, existing_ev in enumerate(evidences_list):
                if existing_ev.nugget_id == snap.nugget_id:
                    existing_idx = idx
                    break

        if existing_idx is not None:
            if grade.label == NuggetLabel.OUT_OF_EVIDENCE:
                study_chunks = _dedup_extend(study_chunks, ev_chunks)
                continue
            if guard_blocked or not _should_replace_evidence(
                evidences_list[existing_idx].label, grade.label
            ):
                continue

            at_old_pos = list(evidences_list)
            at_old_pos[existing_idx] = new_ev
            beta_old, seen_old = replay_skill_beta(
                at_old_pos, claimed_in_cv=claimed_in_cv, config=cfg
            )
            if grade.label == NuggetLabel.CONTRADICTED:
                evidences_list = at_old_pos
                beta, seen_order = beta_old, list(seen_old)
            else:
                at_front = [
                    new_ev,
                    *(ev for i, ev in enumerate(evidences_list) if i != existing_idx),
                ]
                beta_front, seen_front = replay_skill_beta(
                    at_front, claimed_in_cv=claimed_in_cv, config=cfg
                )
                if beta_front.mean > beta_old.mean:
                    evidences_list = at_front
                    beta, seen_order = beta_front, list(seen_front)
                else:
                    evidences_list = at_old_pos
                    beta, seen_order = beta_old, list(seen_old)
            seen_chunks = set(seen_order)
            continue

        if grade.label == NuggetLabel.OUT_OF_EVIDENCE:
            study_chunks = _dedup_extend(study_chunks, ev_chunks)
            evidences_list.append(new_ev)
            continue

        beta = _apply_evidence_step(
            beta,
            seen_chunks,
            seen_order,
            importance=snap.importance,
            label=grade.label,
            chunk_ids=snap.chunk_ids,
            config=cfg,
        )
        evidences_list.append(new_ev)

    updated = SkillState(
        skill_id=skill_state.skill_id,
        beta=beta,
        turns_asked=skill_state.turns_asked,
        current_difficulty=skill_state.current_difficulty,
        seen_chunk_ids=tuple(seen_order),
        evidences=tuple(evidences_list),
        study_chunk_ids=study_chunks,
    )
    return updated, tuple(new_evidences)
