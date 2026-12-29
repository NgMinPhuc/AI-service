"""CV-aware tie-breaking in card selection."""

from __future__ import annotations

from ai_service.domain.models import Card, CardKind
from ai_service.domain.policy import select_card_from_pool


def _card(card_id: str, difficulty: int, embedding: tuple[float, ...] | None) -> Card:
    return Card(
        card_id=card_id,
        skill_ids=("redis",),
        kind=CardKind.MAIN,
        question_text=card_id,
        difficulty=difficulty,
        embedding=embedding,
    )


CARDS = [
    _card("a", 2, (1.0, 0.0)),
    _card("b", 2, (0.0, 1.0)),
    _card("c", 3, (0.6, 0.8)),
    _card("d", 2, None),
]


def _pick(cv: tuple[tuple[float, ...], ...], **kwargs: object) -> str:
    picked = select_card_from_pool(
        CARDS,
        skill_id="redis",
        kind=CardKind.MAIN,
        difficulty=2,
        cv_embeddings=cv,
        **kwargs,  # type: ignore[arg-type]
    )
    assert picked is not None
    return picked.card_id


def test_without_cv_keeps_card_id_order() -> None:
    assert _pick(()) == "a"


def test_different_cvs_get_different_cards() -> None:
    assert _pick(((0.9, 0.1),)) == "a"
    assert _pick(((0.1, 0.9),)) == "b"


def test_best_passage_counts_not_the_average() -> None:
    assert _pick(((-1.0, 0.0), (-1.0, 0.0), (0.0, 1.0))) == "b"


def test_cv_never_overrides_difficulty() -> None:
    # "c" matches this CV exactly but is one level harder.
    assert _pick(((0.6, 0.8),)) == "b"


def test_cv_never_overrides_already_asked() -> None:
    assert _pick(((0.1, 0.9),), exclude_ids=("b",)) == "a"
    assert _pick(((0.1, 0.9),), prior_exclude_ids=("b",)) == "a"
