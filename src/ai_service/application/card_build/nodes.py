"""Pure LangGraph node functions for the Corrective RAG card-build workflow."""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_service.application.card_build.prompts import (
    L2_DRAFT_SYSTEM_PROMPT,
    build_draft_user_prompt,
)
from ai_service.application.card_build.state import (
    CardBuildConfig,
    CardBuildState,
    DraftNuggetPayload,
    VerifiedNuggetPayload,
)
from ai_service.application.knowledge.query_expansion import (
    ScopedRetriever,
    retrieve_with_expansion,
)
from ai_service.domain.models import (
    Card,
    CardKind,
    Chunk,
    L3Verdict,
    Nugget,
    NuggetImportance,
)
from ai_service.domain.ports import (
    CardBank,
    Embedder,
    LLMClient,
    Reranker,
    VerifierClient,
)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "into",
        "when",
        "what",
        "how",
        "why",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "can",
        "will",
        "use",
        "using",
        "used",
        "should",
        "must",
        "each",
        "more",
        "than",
        "then",
        "also",
        "only",
    }
)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{3,}")


@dataclass(frozen=True)
class CardBuildDeps:
    """Port dependencies injected into card-build graph nodes (no infra imports)."""

    retriever: ScopedRetriever
    reranker: Reranker | None
    llm: LLMClient
    verifier: VerifierClient
    embedder: Embedder
    card_bank: CardBank
    config: CardBuildConfig = CardBuildConfig()


def extract_terms(text: str) -> set[str]:
    """Extract normalized domain/code terms (len >= 3, non-stopword) from text."""
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS
    }


def has_term_overlap(nugget_text: str, evidence_texts: Sequence[str]) -> bool:
    """Code rule: nugget must share at least one domain term with its cited chunks."""
    nugget_terms = extract_terms(nugget_text)
    if not nugget_terms:
        return False
    evidence_terms: set[str] = set()
    for text in evidence_texts:
        evidence_terms.update(extract_terms(text))
    return bool(nugget_terms & evidence_terms)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _matches_split(chunk_split: str, target_split: str | None) -> bool:
    if not target_split or target_split.strip().lower() == "all":
        return True
    return chunk_split == target_split


def plan_targets(
    *,
    skill_chunks: dict[str, list[Chunk]],
    existing_counts: dict[str, int],
    cards_per_skill: int = 5,
    target_tier: int = 1,
    target_split: str | None = None,
) -> list[tuple[str, str]]:
    """Select missing (skill_id, heading_path) targets for tier B and split."""
    targets: list[tuple[str, str]] = []
    for skill_id, chunks in skill_chunks.items():
        current = existing_counts.get(skill_id, 0)
        needed = max(0, cards_per_skill - current)
        if needed == 0:
            continue
        seen_headings: set[str] = set()
        for chunk in chunks:
            if chunk.tier != target_tier or not _matches_split(chunk.split, target_split):
                continue
            heading = chunk.heading_path.strip() or skill_id
            if heading in seen_headings:
                continue
            seen_headings.add(heading)
            targets.append((skill_id, heading))
            if len(seen_headings) >= needed:
                break
    return targets


async def node_plan(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Initialize target metadata and select headings via plan_targets when chunks are provided."""
    target_tier = state.get("tier", deps.config.target_tier)
    target_split = state.get("split", deps.config.target_split)
    cards_per_skill = state.get("target_main_cards_per_skill", deps.config.cards_per_skill)

    result: CardBuildState = {
        "tier": target_tier,
        "split": target_split,
        "target_main_cards_per_skill": cards_per_skill,
        "revision_count": state.get("revision_count", 0),
        "cost_usd": state.get("cost_usd", 0.0),
        "skip_reason": None,
        "is_duplicate": False,
        "merged_card_id": None,
        "stored_cards": [],
    }

    skill_chunks = state.get("skill_chunks")
    if skill_chunks is not None:
        planned = plan_targets(
            skill_chunks=skill_chunks,
            existing_counts=state.get("existing_counts", {}),
            cards_per_skill=cards_per_skill,
            target_tier=target_tier,
            target_split=target_split,
        )
        result["planned_targets"] = planned
        if not state.get("heading_path"):
            if planned:
                result["skill_id"] = planned[0][0]
                result["heading_path"] = planned[0][1]
            else:
                result["skip_reason"] = "no_planned_targets"
                result["status"] = "skipped"

    return result


async def node_retrieve(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Hybrid search filtered by heading_path -> rerank top-5 -> relax if top-1 < tau."""
    skill_id = state["skill_id"]
    heading_path = state["heading_path"]
    target_tier = state.get("tier", deps.config.target_tier)
    target_split = state.get("split", deps.config.target_split)

    query = f"{skill_id} {heading_path}".strip()
    expansion = await retrieve_with_expansion(
        query=query,
        retriever=deps.retriever,
        reranker=deps.reranker,
        skill_ids=[skill_id],
        heading_prefix=heading_path,
        tau=deps.config.tau,
        rrf_top_k=deps.config.rrf_top_k,
        rerank_top_n=deps.config.rerank_top_n,
    )

    filtered = [
        c
        for c in expansion.chunks
        if c.tier == target_tier and _matches_split(c.split, target_split)
    ][: deps.config.max_chunks_for_draft]

    if not filtered or expansion.top_score < deps.config.min_score:
        reason = (
            f"weak_retrieval(stage={expansion.stage}, "
            f"top_score={expansion.top_score:.3f}, chunks={len(filtered)})"
        )
        return {
            "chunks": filtered,
            "expansion_stage": expansion.stage,
            "top_score": expansion.top_score,
            "skip_reason": reason,
            "status": "skipped",
        }

    return {
        "chunks": filtered,
        "expansion_stage": expansion.stage,
        "top_score": expansion.top_score,
        "skip_reason": None,
    }


def _parse_draft_payload(
    payload: dict[str, Any],
    allowed_chunk_ids: set[str],
    max_nuggets: int,
) -> tuple[str, int, list[DraftNuggetPayload]]:
    question = str(payload.get("question_text", "")).strip()
    raw_diff = payload.get("difficulty", 3)
    try:
        difficulty = max(1, min(5, int(raw_diff)))
    except (TypeError, ValueError):
        difficulty = 3

    raw_nuggets = payload.get("nuggets", [])
    nuggets: list[DraftNuggetPayload] = []
    if isinstance(raw_nuggets, list):
        for item in raw_nuggets[:max_nuggets]:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            importance = str(item.get("importance", "core")).strip().lower()
            if importance not in ("core", "detail"):
                importance = "core"
            raw_cids = item.get("chunk_ids", [])
            chunk_ids = [
                str(cid)
                for cid in (raw_cids if isinstance(raw_cids, list) else [])
                if str(cid) in allowed_chunk_ids
            ]
            probe_q = str(item.get("probe_question", "")).strip()
            diagnose_q = str(item.get("diagnose_question", "")).strip()
            nuggets.append(
                DraftNuggetPayload(
                    text=text,
                    importance=importance,
                    chunk_ids=chunk_ids,
                    probe_question=probe_q,
                    diagnose_question=diagnose_q,
                )
            )
    return question, difficulty, nuggets


async def node_draft(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """L2 drafting from <=5 chunks (no tools)."""
    chunks = state.get("chunks", [])[: deps.config.max_chunks_for_draft]
    if not chunks:
        return {"skip_reason": "no_chunks_for_draft", "status": "skipped"}

    user_prompt = build_draft_user_prompt(
        skill_id=state["skill_id"],
        heading_path=state["heading_path"],
        chunks=chunks,
        revision_feedback=state.get("revision_feedback", ""),
    )
    payload, cost = await deps.llm.generate_json(
        system_prompt=L2_DRAFT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model_id=deps.config.l2_model_id,
        max_tokens=1536,
    )
    allowed_ids = {c.chunk_id for c in chunks}
    question, difficulty, nuggets = _parse_draft_payload(
        payload,
        allowed_ids,
        deps.config.max_nuggets,
    )
    total_cost = state.get("cost_usd", 0.0) + cost.estimated_cost_usd
    if not question or len(nuggets) < deps.config.min_nuggets:
        return {
            "draft_question": question,
            "draft_difficulty": difficulty,
            "draft_nuggets": nuggets,
            "cost_usd": total_cost,
            "skip_reason": "insufficient_draft_nuggets",
            "status": "dropped",
        }

    return {
        "draft_question": question,
        "draft_difficulty": difficulty,
        "draft_nuggets": nuggets,
        "cost_usd": total_cost,
        "skip_reason": None,
    }


async def node_dedup(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Embed drafted card and check cosine > theta against existing cards."""
    skill_id = state["skill_id"]
    question = state.get("draft_question", "")
    nugget_texts = [n["text"] for n in state.get("draft_nuggets", [])]
    embed_input = " ".join([question, *nugget_texts]).strip()

    embeddings = await deps.embedder.embed_texts([embed_input])
    card_emb = embeddings[0] if embeddings else []

    existing_cards = state.get("existing_cards")
    if existing_cards is None:
        existing_cards, _ = await deps.card_bank.list_cards(
            kind=CardKind.MAIN,
            include_rejected=False,
            limit=500,
            offset=0,
        )

    for existing in existing_cards:
        if not existing.embedding:
            continue
        sim = cosine_similarity(card_emb, existing.embedding)
        if sim > deps.config.dedup_theta:
            if skill_id not in existing.skill_ids:
                updated = replace(
                    existing,
                    skill_ids=(*existing.skill_ids, skill_id),
                )
                await deps.card_bank.save_card(updated)
            return {
                "card_embedding": card_emb,
                "is_duplicate": True,
                "merged_card_id": existing.card_id,
                "status": "merged",
            }

    return {
        "card_embedding": card_emb,
        "is_duplicate": False,
        "merged_card_id": None,
    }


async def node_verify(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """L3 verify each nugget + probe + diagnose against cited chunks + code term check."""
    chunk_map = {c.chunk_id: c.index_text for c in state.get("chunks", [])}
    total_cost = state.get("cost_usd", 0.0)
    verified_list: list[VerifiedNuggetPayload] = []

    for nugget in state.get("draft_nuggets", []):
        evidence = [chunk_map[cid] for cid in nugget["chunk_ids"] if cid in chunk_map]
        if not evidence:
            verified_list.append(
                VerifiedNuggetPayload(
                    **nugget,
                    verdict="unsupported",
                    term_overlap_ok=False,
                    probe_verified=False,
                    diagnose_verified=False,
                )
            )
            continue

        term_ok = has_term_overlap(nugget["text"], evidence)
        l3_verdict, cost = await deps.verifier.verify_nugget(
            nugget_text=nugget["text"],
            evidence_texts=evidence,
        )
        total_cost += cost.estimated_cost_usd

        verdict_val = l3_verdict.value
        if verdict_val == "supported":
            mapped_verdict = "supported" if term_ok else "unsupported"
        elif verdict_val in ("contradicted", "insufficient", "unsupported"):
            mapped_verdict = verdict_val
        else:
            mapped_verdict = "unsupported"

        probe_ok = True
        if nugget["probe_question"]:
            pv, pcost = await deps.verifier.verify_nugget(
                nugget_text=nugget["probe_question"],
                evidence_texts=evidence,
            )
            total_cost += pcost.estimated_cost_usd
            probe_ok = pv.value == "supported"

        diag_ok = True
        if nugget["diagnose_question"]:
            dv, dcost = await deps.verifier.verify_nugget(
                nugget_text=nugget["diagnose_question"],
                evidence_texts=evidence,
            )
            total_cost += dcost.estimated_cost_usd
            diag_ok = dv.value == "supported"

        if mapped_verdict == "supported" and (not probe_ok or not diag_ok):
            mapped_verdict = "insufficient"

        verified_list.append(
            VerifiedNuggetPayload(
                **nugget,
                verdict=mapped_verdict,
                term_overlap_ok=term_ok,
                probe_verified=probe_ok,
                diagnose_verified=diag_ok,
            )
        )

    return {
        "verified_nuggets": verified_list,
        "cost_usd": total_cost,
    }


def route_after_verify(state: CardBuildState, max_revisions: int = 1, min_nuggets: int = 3) -> str:
    """Deterministic code-based routing after L3 verification.

    Routes:
      - "store": >= min_nuggets supported (no issues left, or revision budget used)
      - "expand_and_revise": any unsupported nugget and revision_count < max_revisions
      - "revise_from_chunks": any contradicted nugget and revision_count < max_revisions
      - "drop": < min_nuggets viable nuggets
    """
    verified = state.get("verified_nuggets", [])
    revision_count = state.get("revision_count", 0)

    # Drop 'insufficient' nuggets
    remaining = [n for n in verified if n["verdict"] != "insufficient"]
    supported = [n for n in remaining if n["verdict"] == "supported"]
    unsupported = [n for n in remaining if n["verdict"] == "unsupported"]
    contradicted = [n for n in remaining if n["verdict"] == "contradicted"]

    if not unsupported and not contradicted:
        return "store" if len(supported) >= min_nuggets else "drop"

    if revision_count >= max_revisions:
        return "store" if len(supported) >= min_nuggets else "drop"

    if unsupported:
        return "expand_and_revise"
    if contradicted:
        return "revise_from_chunks"
    return "drop"


async def node_revise(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Single-loop revision: broaden retrieval for unsupported, or revise for contradicted."""
    route = route_after_verify(
        state,
        max_revisions=deps.config.max_revisions,
        min_nuggets=deps.config.min_nuggets,
    )
    chunks = list(state.get("chunks", []))
    skill_id = state["skill_id"]
    heading_path = state["heading_path"]

    if route == "expand_and_revise":
        query = f"{skill_id} {heading_path}".strip()
        broader = await deps.retriever.search(
            query,
            skill_ids=[skill_id],
            top_k=deps.config.rrf_top_k,
            heading_prefix=None,
        )
        target_tier = state.get("tier", deps.config.target_tier)
        target_split = state.get("split", deps.config.target_split)
        existing_ids = {c.chunk_id for c in chunks}
        candidates = [
            c
            for c in broader
            if c.tier == target_tier
            and _matches_split(c.split, target_split)
            and c.chunk_id not in existing_ids
        ]
        if candidates:
            if deps.reranker is not None:
                reranked_new = await deps.reranker.rerank(
                    query,
                    candidates,
                    top_n=deps.config.rerank_top_n,
                )
            else:
                reranked_new = sorted(candidates, key=lambda c: c.score, reverse=True)[
                    : deps.config.rerank_top_n
                ]
            if reranked_new:
                combined = sorted(
                    [*chunks, *reranked_new],
                    key=lambda c: c.score,
                    reverse=True,
                )[: deps.config.max_chunks_for_draft]
                new_ids = {c.chunk_id for c in reranked_new}
                if combined and not any(c.chunk_id in new_ids for c in combined):
                    combined = [*combined[:-1], reranked_new[0]]
                chunks = combined

    issues = [
        f"- [{n['verdict']}] {n['text']}"
        for n in state.get("verified_nuggets", [])
        if n["verdict"] != "supported"
    ]
    feedback = (
        f"Route={route}. Fix or replace these nuggets using ONLY the provided chunks:\n"
        + "\n".join(issues)
    )

    user_prompt = build_draft_user_prompt(
        skill_id=skill_id,
        heading_path=heading_path,
        chunks=chunks,
        revision_feedback=feedback,
    )
    payload, cost = await deps.llm.generate_json(
        system_prompt=L2_DRAFT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model_id=deps.config.l2_model_id,
        max_tokens=1536,
    )
    allowed_ids = {c.chunk_id for c in chunks}
    question, difficulty, nuggets = _parse_draft_payload(
        payload,
        allowed_ids,
        deps.config.max_nuggets,
    )
    return {
        "chunks": chunks,
        "draft_question": question or state.get("draft_question", ""),
        "draft_difficulty": difficulty,
        "draft_nuggets": nuggets,
        "route_decision": route,
        "revision_count": state.get("revision_count", 0) + 1,
        "revision_feedback": feedback,
        "cost_usd": state.get("cost_usd", 0.0) + cost.estimated_cost_usd,
    }


async def node_store(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Persist verified main card + per-nugget probe & diagnose cards to CardBank."""
    skill_id = state["skill_id"]
    supported = [
        n for n in state.get("verified_nuggets", []) if n["verdict"] == "supported"
    ]
    if len(supported) < deps.config.min_nuggets:
        return {"status": "dropped", "skip_reason": "fewer_than_min_verified_nuggets"}

    main_card_id = f"card_{uuid.uuid4().hex[:12]}"
    nugget_models: list[Nugget] = []
    child_cards: list[Card] = []

    for item in supported:
        nugget_id = f"nug_{uuid.uuid4().hex[:12]}"
        importance = (
            NuggetImportance.CORE
            if item["importance"] == "core"
            else NuggetImportance.DETAIL
        )
        nugget_models.append(
            Nugget(
                nugget_id=nugget_id,
                card_id=main_card_id,
                text=item["text"],
                importance=importance,
                chunk_ids=tuple(item["chunk_ids"]),
                verified=True,
                verdict=L3Verdict.SUPPORTED,
            )
        )
        if item["probe_question"]:
            child_cards.append(
                Card(
                    card_id=f"probe_{uuid.uuid4().hex[:12]}",
                    skill_ids=(skill_id,),
                    kind=CardKind.PROBE,
                    question_text=item["probe_question"],
                    difficulty=state.get("draft_difficulty", 3),
                    parent_card_id=main_card_id,
                )
            )
        if item["diagnose_question"]:
            child_cards.append(
                Card(
                    card_id=f"diag_{uuid.uuid4().hex[:12]}",
                    skill_ids=(skill_id,),
                    kind=CardKind.DIAGNOSE,
                    question_text=item["diagnose_question"],
                    difficulty=state.get("draft_difficulty", 3),
                    parent_card_id=main_card_id,
                )
            )

    emb = state.get("card_embedding")
    main_card = Card(
        card_id=main_card_id,
        skill_ids=(skill_id,),
        kind=CardKind.MAIN,
        question_text=state["draft_question"],
        difficulty=state.get("draft_difficulty", 3),
        nuggets=tuple(nugget_models),
        embedding=tuple(emb) if emb else None,
    )
    await deps.card_bank.save_card(main_card)
    for child in child_cards:
        await deps.card_bank.save_card(child)

    return {
        "stored_cards": [main_card, *child_cards],
        "route_decision": "store",
        "status": "stored",
    }


async def node_drop(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Terminal node when a card fails verification or has < min_nuggets."""
    _ = deps
    return {
        "route_decision": "drop",
        "status": "dropped",
        "skip_reason": state.get("skip_reason") or "dropped_after_verify",
    }
