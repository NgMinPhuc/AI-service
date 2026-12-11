"""TypedDict state and configuration for the Corrective RAG card-build workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from ai_service.domain.models import Card, Chunk


@dataclass(frozen=True)
class CardBuildConfig:
    """Thresholds and model configuration for card-bank generation."""

    l2_model_id: str = "deepseek.v3.2"
    tau: float = 0.50
    min_score: float = 0.25
    dedup_theta: float = 0.85
    rrf_top_k: int = 20
    rerank_top_n: int = 5
    max_chunks_for_draft: int = 5
    min_nuggets: int = 3
    max_nuggets: int = 5
    max_revisions: int = 1
    cards_per_skill: int = 5
    max_budget_usd: float = 1.0
    target_tier: int = 1
    target_split: str | None = None


class DraftNuggetPayload(TypedDict):
    text: str
    importance: str
    chunk_ids: list[str]
    probe_question: str
    diagnose_question: str
    evidence_quote: str


class VerifiedNuggetPayload(TypedDict):
    text: str
    importance: str
    chunk_ids: list[str]
    probe_question: str
    diagnose_question: str
    evidence_quote: str
    verdict: str  # "supported" | "contradicted" | "unsupported" | "insufficient"
    term_overlap_ok: bool
    probe_verified: bool
    diagnose_verified: bool
    reason: str


class CardBuildState(TypedDict, total=False):
    """LangGraph state for building a single interview card from (skill_id, heading_path)."""

    # Target specification
    skill_id: str
    heading_path: str
    tier: int
    split: str | None
    target_main_cards_per_skill: int
    skill_chunks: dict[str, list[Chunk]]
    existing_counts: dict[str, int]
    planned_targets: list[tuple[str, str]]

    # Existing cards snapshot (for dedup)
    existing_cards: list[Card]

    # Retrieval outputs
    chunks: list[Chunk]
    retrieval_heading: str
    expansion_stage: int
    top_score: float
    skip_reason: str | None

    # L2 Draft outputs
    draft_question: str
    draft_difficulty: int
    draft_nuggets: list[DraftNuggetPayload]

    # Dedup outputs
    card_embedding: list[float]
    is_duplicate: bool
    merged_card_id: str | None

    # L3 Verify outputs
    verified_nuggets: list[VerifiedNuggetPayload]

    # Routing & revision loop (<= 1 revision)
    route_decision: str
    revision_count: int
    revision_feedback: str

    # Persistence & accounting
    stored_cards: list[Card]
    cost_usd: float
    status: str  # "stored" | "merged" | "skipped" | "dropped"
    drop_reason: str | None
    raw_metadata: dict[str, Any]
