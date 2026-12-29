"""Card selection protocol and pure-stdlib deterministic selector (POLICY.md §3)."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Protocol

from ai_service.domain.models import Card, CardKind
from ai_service.domain.policy.similarity import cosine_similarity


class CardPicker(Protocol):
    """Port for selecting interview cards during a session."""

    async def available_skills(self, skill_ids: Sequence[str]) -> set[str]:
        """Return subset of `skill_ids` that have at least one non-rejected card."""
        ...

    async def pick(
        self,
        *,
        skill_id: str,
        kind: CardKind,
        difficulty: int,
        exclude_ids: Collection[str] = (),
        prior_exclude_ids: Collection[str] = (),
        parent_card_id: str | None = None,
        target_nugget_id: str | None = None,
        cv_embeddings: Sequence[Sequence[float]] = (),
    ) -> Card | None:
        """Pick best matching non-rejected card (reuses prior_exclude_ids if unasked exhausted)."""
        ...

    async def list_follow_ups(
        self,
        *,
        parent_card_id: str,
        kind: CardKind,
        exclude_ids: Collection[str] = (),
    ) -> list[Card]:
        """Return non-rejected follow-up cards for `parent_card_id` and `kind`."""
        ...


def select_card_from_pool(
    cards: Sequence[Card],
    *,
    skill_id: str,
    kind: CardKind,
    difficulty: int,
    exclude_ids: Collection[str] = (),
    prior_exclude_ids: Collection[str] = (),
    parent_card_id: str | None = None,
    target_nugget_id: str | None = None,
    cv_embeddings: Sequence[Sequence[float]] = (),
) -> Card | None:
    """Deterministic card selection over an in-memory sequence of cards.

    Rules (POLICY.md §3 & Plan 004 Step 5):
      1. Never pick rejected cards (`card.is_rejected`).
      2. Match `skill_id` in `card.skill_ids` and `card.kind == kind`.
      3. Never pick cards in `exclude_ids` (already asked in current session);
         return `None` if all matching cards are excluded.
      4. Prefer cards NOT in `prior_exclude_ids` (asked in prior sessions); only reuse
         them when the unasked bank is exhausted (POLICY "trừ khi hết thẻ").
      5. Prefer cards matching `parent_card_id` (if given) and/or containing `target_nugget_id`.
      6. Rank by closest `abs(card.difficulty - difficulty)`, then difficulty.
      7. Among cards still tied, prefer the one closest to any CV passage in
         `cv_embeddings`, then `card_id`. The CV never changes skill or difficulty.
    """
    excluded = set(exclude_ids)
    prior_excluded = set(prior_exclude_ids)
    matching = [
        c
        for c in cards
        if (not c.is_rejected)
        and (skill_id in c.skill_ids)
        and (c.kind == kind)
        and (c.card_id not in excluded)
    ]
    if not matching:
        return None

    def _has_nugget(card: Card) -> bool:
        if not target_nugget_id:
            return False
        return any(n.nugget_id == target_nugget_id for n in card.nuggets)

    def _rule_key(card: Card) -> tuple[int, int, int, int, int]:
        prior_asked = 1 if card.card_id in prior_excluded else 0
        parent_mismatch = (
            0 if (parent_card_id and card.parent_card_id == parent_card_id) else 1
        )
        nugget_mismatch = 0 if _has_nugget(card) else 1
        diff_dist = abs(card.difficulty - difficulty)
        return (
            prior_asked,
            parent_mismatch,
            nugget_mismatch,
            diff_dist,
            card.difficulty,
        )

    best_key = min(_rule_key(c) for c in matching)
    tied = [c for c in matching if _rule_key(c) == best_key]

    def _cv_similarity(card: Card) -> float:
        if not card.embedding:
            return 0.0
        return max((cosine_similarity(card.embedding, e) for e in cv_embeddings), default=0.0)

    return min(tied, key=lambda c: (-_cv_similarity(c), c.card_id))
