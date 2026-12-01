"""Beta posterior update rules (POLICY.md §2, pure stdlib)."""

from __future__ import annotations

from collections.abc import Sequence

from ai_service.domain.models import NuggetImportance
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


def update_skill_state(
    skill_state: SkillState,
    active_card: ActiveCardState,
    grades: Sequence[NuggetGrade],
    config: PolicyConfig | None = None,
) -> tuple[SkillState, tuple[NuggetEvidence, ...]]:
    """Update a skill's Beta posterior, seen_chunk_ids, evidences, and study_chunk_ids.

    Chunk deduplication rule (POLICY.md §2):
      - Each evidence chunk is counted at most once per skill (`seen_chunk_ids`).
      - If a nugget has chunk_ids and all of them have already been seen for this skill,
        its Beta update is skipped (evidence is still recorded for reporting).
      - `out_of_evidence` never changes Beta; its chunks are recorded in `study_chunk_ids`.
    """
    cfg = config or PolicyConfig()
    nugget_by_id: dict[str, CardNuggetSnapshot] = {n.nugget_id: n for n in active_card.nuggets}

    beta = skill_state.beta
    seen_chunks = set(skill_state.seen_chunk_ids)
    seen_order = list(skill_state.seen_chunk_ids)
    study_chunks = skill_state.study_chunk_ids
    new_evidences: list[NuggetEvidence] = []

    for grade in grades:
        snap = nugget_by_id.get(grade.nugget_id)
        if snap is None:
            continue

        if grade.label == NuggetLabel.OUT_OF_EVIDENCE:
            extra_chunks = grade.out_of_evidence_chunk_ids or snap.chunk_ids
            study_chunks = _dedup_extend(study_chunks, extra_chunks)
            new_evidences.append(
                NuggetEvidence(
                    skill_id=skill_state.skill_id,
                    nugget_id=snap.nugget_id,
                    nugget_text=snap.text,
                    importance=snap.importance,
                    label=grade.label,
                    quote=grade.quote,
                    card_id=active_card.card_id,
                    chunk_ids=extra_chunks,
                )
            )
            continue

        # Count chunk at most once per skill.
        has_chunks = len(snap.chunk_ids) > 0
        unseen_chunks = [c for c in snap.chunk_ids if c not in seen_chunks]
        should_update_beta = (not has_chunks) or (len(unseen_chunks) > 0)

        if should_update_beta:
            beta = apply_nugget_label(beta, snap.importance, grade.label, cfg)
            for chunk_id in unseen_chunks:
                seen_chunks.add(chunk_id)
                seen_order.append(chunk_id)

        new_evidences.append(
            NuggetEvidence(
                skill_id=skill_state.skill_id,
                nugget_id=snap.nugget_id,
                nugget_text=snap.text,
                importance=snap.importance,
                label=grade.label,
                quote=grade.quote,
                card_id=active_card.card_id,
                chunk_ids=snap.chunk_ids,
            )
        )

    updated = SkillState(
        skill_id=skill_state.skill_id,
        beta=beta,
        turns_asked=skill_state.turns_asked,
        current_difficulty=skill_state.current_difficulty,
        seen_chunk_ids=tuple(seen_order),
        evidences=skill_state.evidences + tuple(new_evidences),
        study_chunk_ids=study_chunks,
    )
    return updated, tuple(new_evidences)
