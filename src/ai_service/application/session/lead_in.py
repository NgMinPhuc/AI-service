"""CV-grounded lead-in selection via cosine similarity (Plan 005 Step 1)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ai_service.domain.policy.models import CvPassage, CvPassageType

DEFAULT_LEAD_IN_THRESHOLD = 0.55
_MAX_SNIPPET_CHARS = 120


@dataclass(frozen=True)
class LeadInResult:
    """Selected CV lead-in text and source passage ID (empty when below threshold)."""

    lead_in_text: str = ""
    cv_passage_id: str = ""
    score: float = 0.0


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense vectors (pure stdlib)."""
    if not a or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 0.0:
        return 0.0
    return dot / denom


def _excerpt(text: str, max_chars: int = _MAX_SNIPPET_CHARS) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def _format_lead_in(passage: CvPassage) -> str:
    snippet = _excerpt(passage.text)
    if not snippet:
        return ""
    if passage.passage_type == CvPassageType.PROJECT:
        return f'In your project ("{snippet}"), '
    if passage.passage_type == CvPassageType.EXPERIENCE:
        return f'In your experience ("{snippet}"), '
    return f'Building on your background ("{snippet}"), '


def select_lead_in(
    card_embedding: Sequence[float] | None,
    cv_passages: Sequence[CvPassage],
    *,
    threshold: float = DEFAULT_LEAD_IN_THRESHOLD,
) -> LeadInResult:
    """Pick the highest-cosine CV passage >= threshold and format a template lead-in.

    Returns an empty `LeadInResult` if the card has no embedding, no passage has a
    matching embedding, or the best cosine similarity is below `threshold`.
    """
    if not card_embedding or not cv_passages:
        return LeadInResult()

    best_passage: CvPassage | None = None
    best_score = -1.0

    for passage in cv_passages:
        if not passage.embedding or not passage.text.strip():
            continue
        score = cosine_similarity(card_embedding, passage.embedding)
        if score > best_score:
            best_score = score
            best_passage = passage

    if best_passage is None or best_score < threshold:
        return LeadInResult(score=max(0.0, best_score))

    lead_in_text = _format_lead_in(best_passage)
    if not lead_in_text:
        return LeadInResult(score=best_score)

    return LeadInResult(
        lead_in_text=lead_in_text,
        cv_passage_id=best_passage.passage_id,
        score=round(best_score, 6),
    )


def format_question_with_lead_in(lead_in_text: str, question_text: str) -> str:
    """Combine optional lead-in prefix with the card's question text."""
    lead = lead_in_text.strip()
    question = question_text.strip()
    if not lead:
        return question
    if not question:
        return lead
    return f"{lead} {question}"
