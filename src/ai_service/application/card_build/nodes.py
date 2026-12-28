"""Pure LangGraph node functions for the Corrective RAG card-build workflow."""

from __future__ import annotations

import math
import re
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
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

_META_QUESTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:a|the)\s+candidate\b(?!\s+key\b)", re.IGNORECASE),
    re.compile(r"\b(?:an?|the)\s+interviewer\b", re.IGNORECASE),
    re.compile(r"\b(?:create|write|draft|ask)\s+a\s+question\b", re.IGNORECASE),
    re.compile(
        r"\b(?:the\s+)?provided\s+(?:source|sources|documentation|docs|chunks?|material|text|context)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bsource\s+chunks?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:in|from|according\s+to)\s+the\s+(?:provided\s+)?(?:source\s+material|given\s+chunks?)\b",
        re.IGNORECASE,
    ),
)


_LEADER_ELECTION_RE = re.compile(r"(?i)\b(?:raft|paxos|quorum|leader\s+election|followers?)\b")


def check_question_quality(text: str) -> str | None:
    """Return a short reason if a question is non-English or meta-phrased, else None.

    Narrow by design: technical terms like 'candidate key', 'release candidate',
    'source code', and 'documentation' as the subject of a question pass.
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    latin_letters = 0
    non_latin_letters = 0
    for ch in cleaned:
        if ch.isalpha():
            if "LATIN" in unicodedata.name(ch, ""):
                latin_letters += 1
            else:
                non_latin_letters += 1

    total_letters = latin_letters + non_latin_letters
    if total_letters > 0 and non_latin_letters > latin_letters:
        return "non_english_question"

    # In leader election "a candidate" is a node state, not the interviewee.
    checked = cleaned
    if _LEADER_ELECTION_RE.search(cleaned):
        checked = re.sub(r"(?i)\b(?:a|the)\s+candidate\b", "", cleaned)
    for pattern in _META_QUESTION_PATTERNS:
        if pattern.search(checked):
            return "meta_interview_or_source_reference"

    return None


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
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:\-|]+\|?\s*$", re.MULTILINE)
_MD_SYNTAX_RE = re.compile(r"[|*`#>_~\[\]()]")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_PLACEHOLDER_QUESTION_RE = re.compile(
    r"^(?:"
    r"n\s*/\s*a"
    r"|not\s+(?:available|applicable|provided|specified|found|given)"
    r"|none(?:\s+(?:available|applicable|provided|specified|found|given))?"
    r"|unknown"
    r"|no\s+question(?:\s+(?:available|provided|found|given))?"
    r"|tbd"
    r")(?:\s*$|\s*[-:.,;()\[\]]|\s+-\s)",
    re.IGNORECASE,
)


def _is_placeholder_question(question: str) -> bool:
    """Return True if question is empty or a placeholder like 'N/A - ...' or 'None'."""
    stripped = question.strip()
    if not stripped:
        return True
    return bool(_PLACEHOLDER_QUESTION_RE.match(stripped))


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
    return {tok.lower() for tok in _TOKEN_RE.findall(text) if tok.lower() not in _STOPWORDS}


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


def _heading_segments(heading_path: str) -> list[str]:
    return [seg.strip() for seg in heading_path.split(" > ") if seg.strip()]


def _heading_prefix_key(heading_path: str, max_depth: int = 3) -> str:
    segments = _heading_segments(heading_path)
    return " > ".join(segments[:max_depth]) if segments else heading_path.strip()


def _relax_heading_prefix(heading_path: str) -> str | None:
    """Drop the last ' > ' segment, never going shorter than 2 segments ('skill > X')."""
    segments = _heading_segments(heading_path)
    if len(segments) <= 2:
        return None
    return " > ".join(segments[:-1])


def plan_targets(
    *,
    skill_chunks: dict[str, list[Chunk]],
    existing_counts: dict[str, int],
    cards_per_skill: int = 5,
    target_tier: int = 1,
    target_split: str | None = None,
    exclude_targets: AbstractSet[tuple[str, str]] = frozenset(),
) -> list[tuple[str, str]]:
    """Select missing (skill_id, heading_path) targets for tier B and split.

    Prefers distinct headings at depth <= 3 (deduped by first 3 segments) before
    falling back to deeper headings that share a 3-segment prefix.
    Skips any (skill_id, heading) pair present in `exclude_targets`.
    """
    targets: list[tuple[str, str]] = []
    for skill_id, chunks in skill_chunks.items():
        current = existing_counts.get(skill_id, 0)
        needed = max(0, cards_per_skill - current)
        if needed == 0:
            continue
        unique_headings: list[str] = []
        seen_headings: set[str] = set()
        for chunk in chunks:
            if chunk.tier != target_tier or not _matches_split(chunk.split, target_split):
                continue
            heading = chunk.heading_path.strip() or skill_id
            if (skill_id, heading) in exclude_targets:
                continue
            if heading in seen_headings:
                continue
            seen_headings.add(heading)
            unique_headings.append(heading)

        selected: list[str] = []
        fallback: list[str] = []
        seen_prefixes: set[str] = set()
        for heading in unique_headings:
            prefix_key = _heading_prefix_key(heading, max_depth=3)
            if prefix_key not in seen_prefixes:
                seen_prefixes.add(prefix_key)
                selected.append(heading)
                if len(selected) >= needed:
                    break
            else:
                fallback.append(heading)

        if len(selected) < needed:
            selected.extend(fallback[: needed - len(selected)])

        for heading in selected:
            targets.append((skill_id, heading))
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
    """Hybrid search by heading_path -> rerank top-5 -> relax if top-1 < tau or <2 chunks."""
    skill_id = state["skill_id"]
    heading_path = state["heading_path"]
    target_tier = state.get("tier", deps.config.target_tier)
    target_split = state.get("split", deps.config.target_split)

    query = f"{skill_id} {heading_path}".strip()
    used_heading = heading_path
    expansion = await retrieve_with_expansion(
        query=query,
        retriever=deps.retriever,
        reranker=deps.reranker,
        skill_ids=[skill_id],
        heading_prefix=used_heading,
        tau=deps.config.tau,
        rrf_top_k=deps.config.rrf_top_k,
        rerank_top_n=deps.config.rerank_top_n,
    )

    filtered = [
        c
        for c in expansion.chunks
        if c.tier == target_tier and _matches_split(c.split, target_split)
    ][: deps.config.max_chunks_for_draft]

    # Relax heading_prefix up to 2 parent levels (never shorter than 2 segments: "skill > X")
    for _ in range(2):
        if len(filtered) >= 2:
            break
        relaxed = _relax_heading_prefix(used_heading)
        if relaxed is None:
            break
        used_heading = relaxed
        expansion = await retrieve_with_expansion(
            query=query,
            retriever=deps.retriever,
            reranker=deps.reranker,
            skill_ids=[skill_id],
            heading_prefix=used_heading,
            tau=deps.config.tau,
            rrf_top_k=deps.config.rrf_top_k,
            rerank_top_n=deps.config.rerank_top_n,
        )
        filtered = [
            c
            for c in expansion.chunks
            if c.tier == target_tier and _matches_split(c.split, target_split)
        ][: deps.config.max_chunks_for_draft]

    if len(filtered) < 2:
        return {
            "chunks": filtered,
            "retrieval_heading": used_heading,
            "expansion_stage": expansion.stage,
            "top_score": expansion.top_score,
            "skip_reason": "too_few_chunks",
            "status": "skipped",
        }

    if expansion.top_score < deps.config.min_score:
        reason = (
            f"weak_retrieval(stage={expansion.stage}, "
            f"top_score={expansion.top_score:.3f}, chunks={len(filtered)})"
        )
        return {
            "chunks": filtered,
            "retrieval_heading": used_heading,
            "expansion_stage": expansion.stage,
            "top_score": expansion.top_score,
            "skip_reason": reason,
            "status": "skipped",
        }

    return {
        "chunks": filtered,
        "retrieval_heading": used_heading,
        "expansion_stage": expansion.stage,
        "top_score": expansion.top_score,
        "skip_reason": None,
    }


def _normalize_for_quote_match(text: str) -> str:
    cleaned = _MD_TABLE_SEP_RE.sub(" ", text.lower())
    cleaned = _MD_SYNTAX_RE.sub(" ", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return cleaned.strip()


def _quote_matches_chunk(norm_quote: str, chunk_text: str) -> bool:
    if not norm_quote:
        return False
    norm_chunk = _normalize_for_quote_match(chunk_text)
    if norm_quote in norm_chunk:
        return True
    quote_tokens = [tok for tok in norm_quote.split() if len(tok) >= 2]
    if not quote_tokens:
        return False
    chunk_token_set = {tok for tok in norm_chunk.split() if len(tok) >= 2}
    matched = sum(1 for tok in quote_tokens if tok in chunk_token_set)
    return (matched / len(quote_tokens)) >= 0.80


def is_valid_evidence_quote(
    evidence_quote: str,
    chunk_ids: Sequence[str],
    chunk_map: Mapping[str, str],
) -> bool:
    """Check if evidence_quote matches any cited chunk (normalized substring or >=80% tokens)."""
    norm_quote = _normalize_for_quote_match(evidence_quote)
    if not norm_quote:
        return False
    return any(
        _quote_matches_chunk(norm_quote, chunk_map[cid]) for cid in chunk_ids if cid in chunk_map
    )


def _find_matching_chunk_id(
    evidence_quote: str,
    chunk_ids: Sequence[str],
    chunk_map: Mapping[str, str],
) -> str | None:
    norm_quote = _normalize_for_quote_match(evidence_quote)
    if not norm_quote:
        return None
    for cid in chunk_ids:
        if cid in chunk_map and _quote_matches_chunk(norm_quote, chunk_map[cid]):
            return cid
    cited_set = set(chunk_ids)
    for cid, text in chunk_map.items():
        if cid not in cited_set and _quote_matches_chunk(norm_quote, text):
            return cid
    return None


def _parse_draft_payload(
    payload: dict[str, Any],
    allowed_chunk_ids: set[str],
    max_nuggets: int,
    *,
    chunk_map: Mapping[str, str] | None = None,
) -> tuple[str, int, list[DraftNuggetPayload]]:
    question = str(payload.get("question_text", "")).strip()
    if _is_placeholder_question(question):
        question = ""
    raw_diff = payload.get("difficulty", 3)
    try:
        difficulty = max(1, min(5, int(raw_diff)))
    except (TypeError, ValueError):
        difficulty = 3

    raw_nuggets = payload.get("nuggets", [])
    nuggets: list[DraftNuggetPayload] = []
    if isinstance(raw_nuggets, list):
        for item in raw_nuggets:
            if len(nuggets) >= max_nuggets:
                break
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
            evidence_quote = str(item.get("evidence_quote", "")).strip()
            if chunk_map is not None:
                matched_cid = _find_matching_chunk_id(evidence_quote, chunk_ids, chunk_map)
                if matched_cid is not None:
                    if matched_cid not in chunk_ids:
                        chunk_ids.append(matched_cid)
                else:
                    evidence_quote = ""
            if not chunk_ids:
                continue
            probe_q = str(item.get("probe_question", "")).strip()
            diagnose_q = str(item.get("diagnose_question", "")).strip()
            nuggets.append(
                DraftNuggetPayload(
                    text=text,
                    importance=importance,
                    chunk_ids=chunk_ids,
                    probe_question=probe_q,
                    diagnose_question=diagnose_q,
                    evidence_quote=evidence_quote,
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
    chunk_map = {c.chunk_id: c.index_text for c in chunks}
    question, difficulty, nuggets = _parse_draft_payload(
        payload,
        allowed_ids,
        deps.config.max_nuggets,
        chunk_map=chunk_map,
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
    """L3 verify all nuggets, probes, and diagnoses of a card in ONE batched call."""
    chunks = state.get("chunks", [])
    chunk_map = {c.chunk_id: c.index_text for c in chunks}
    evidence = [c.index_text for c in chunks]
    draft_nuggets = state.get("draft_nuggets", [])
    total_cost = state.get("cost_usd", 0.0)

    if not draft_nuggets:
        return {"verified_nuggets": [], "cost_usd": total_cost}

    results, cost = await deps.verifier.verify_card(
        question=state.get("draft_question", ""),
        nuggets=draft_nuggets,
        evidence=evidence,
    )
    total_cost += cost.estimated_cost_usd

    verified_list: list[VerifiedNuggetPayload] = []
    for idx, nugget in enumerate(draft_nuggets):
        cited = [chunk_map[cid] for cid in nugget["chunk_ids"] if cid in chunk_map]
        if not cited:
            verified_list.append(
                VerifiedNuggetPayload(
                    **nugget,
                    verdict="unsupported",
                    term_overlap_ok=False,
                    probe_verified=False,
                    diagnose_verified=False,
                    reason="no valid cited chunks",
                )
            )
            continue

        res = results[idx] if idx < len(results) else {}
        raw_verdict = res.get("verdict", "unsupported")
        verdict_val = (
            raw_verdict.value
            if isinstance(raw_verdict, L3Verdict)
            else str(raw_verdict).strip().lower()
        )
        if verdict_val not in ("supported", "contradicted", "insufficient", "unsupported"):
            verdict_val = "unsupported"

        # Keyword overlap is a diagnostic flag only; never downgrades verdict.
        term_ok = has_term_overlap(nugget["text"], cited)
        # Bad probe/diagnose marks only that question for fix; never downgrades the nugget.
        probe_issue = (
            check_question_quality(nugget["probe_question"]) if nugget["probe_question"] else None
        )
        diag_issue = (
            check_question_quality(nugget["diagnose_question"])
            if nugget["diagnose_question"]
            else None
        )
        probe_ok = (
            True
            if not nugget["probe_question"]
            else (bool(res.get("probe_ok", True)) and probe_issue is None)
        )
        diag_ok = (
            True
            if not nugget["diagnose_question"]
            else (bool(res.get("diagnose_ok", True)) and diag_issue is None)
        )
        reason_parts = [str(res.get("reason", "")).strip()]
        if probe_issue:
            reason_parts.append(f"probe:{probe_issue}")
        if diag_issue:
            reason_parts.append(f"diagnose:{diag_issue}")
        reason = "; ".join(p for p in reason_parts if p)

        verified_list.append(
            VerifiedNuggetPayload(
                **nugget,
                verdict=verdict_val,
                term_overlap_ok=term_ok,
                probe_verified=probe_ok,
                diagnose_verified=diag_ok,
                reason=reason,
            )
        )

    raw_metadata = dict(state.get("raw_metadata", {}))
    main_q_issue = check_question_quality(state.get("draft_question", ""))
    if main_q_issue is not None:
        raw_metadata["question_flagged"] = True
        raw_metadata["question_issue"] = main_q_issue
    else:
        raw_metadata.pop("question_flagged", None)
        raw_metadata.pop("question_issue", None)

    return {
        "verified_nuggets": verified_list,
        "cost_usd": total_cost,
        "raw_metadata": raw_metadata,
    }


def route_after_verify(state: CardBuildState, max_revisions: int = 1, min_nuggets: int = 3) -> str:
    """Deterministic code-based routing after L3 verification.

    Routes:
      - "store": >= min_nuggets supported (no issues left, or revision budget used)
      - "expand_and_revise": any unsupported nugget and revision_count < max_revisions
      - "revise_from_chunks": contradicted nugget or flagged main question (< max_revisions)
      - "drop": < min_nuggets viable nuggets (or flagged main question after max_revisions)
    """
    verified = state.get("verified_nuggets", [])
    revision_count = state.get("revision_count", 0)
    question_flagged = bool(state.get("raw_metadata", {}).get("question_flagged", False))

    # Drop 'insufficient' nuggets
    remaining = [n for n in verified if n["verdict"] != "insufficient"]
    supported = [n for n in remaining if n["verdict"] == "supported"]
    unsupported = [n for n in remaining if n["verdict"] == "unsupported"]
    contradicted = [n for n in remaining if n["verdict"] == "contradicted"]

    if not unsupported and not contradicted and not question_flagged:
        return "store" if len(supported) >= min_nuggets else "drop"

    if revision_count >= max_revisions:
        if question_flagged:
            return "drop"
        return "store" if len(supported) >= min_nuggets else "drop"

    if unsupported:
        return "expand_and_revise"
    if contradicted or question_flagged:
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

    verified_nuggets = state.get("verified_nuggets", [])
    kept_nuggets: list[DraftNuggetPayload] = [
        DraftNuggetPayload(
            text=n["text"],
            importance=n["importance"],
            chunk_ids=list(n["chunk_ids"]),
            probe_question=n["probe_question"],
            diagnose_question=n["diagnose_question"],
            evidence_quote=n.get("evidence_quote", ""),
        )
        for n in verified_nuggets
        if n["verdict"] == "supported"
    ]
    failed_nuggets = [n for n in verified_nuggets if n["verdict"] != "supported"]
    # Replace failed nuggets only; refilling to max_nuggets would pad the card again.
    min_needed = max(0, deps.config.min_nuggets - len(kept_nuggets))
    needed = min(
        max(min_needed, len(failed_nuggets)),
        max(0, deps.config.max_nuggets - len(kept_nuggets)),
    )

    raw_existing_question = state.get("draft_question", "")
    existing_question = (
        "" if _is_placeholder_question(raw_existing_question) else raw_existing_question.strip()
    )
    question_flagged = bool(state.get("raw_metadata", {}).get("question_flagged", False))

    issues: list[str] = []
    if question_flagged:
        q_issue = str(state.get("raw_metadata", {}).get("question_issue", "invalid question"))
        issues.append(
            f"- [fix main_question] Rewrite question_text in English addressed directly to the "
            f"interviewee ('you') without meta-references (reason: {q_issue})"
        )
    for n in verified_nuggets:
        reason_suffix = f" (reason: {n['reason']})" if n.get("reason") else ""
        if n["verdict"] != "supported":
            issues.append(f"- [{n['verdict']}] {n['text']}{reason_suffix}")
        elif not n.get("probe_verified", True) or not n.get("diagnose_verified", True):
            bad_qs = [
                q
                for q, ok in (
                    ("probe_question", n.get("probe_verified", True)),
                    ("diagnose_question", n.get("diagnose_verified", True)),
                )
                if not ok
            ]
            issues.append(f"- [fix {'+'.join(bad_qs)}] {n['text']}{reason_suffix}")
    feedback = (
        f"Route={route}. Fix or replace these nuggets/questions using ONLY the provided chunks:\n"
        + "\n".join(issues)
    )

    if needed == 0 and not question_flagged:
        return {
            "chunks": chunks,
            "draft_question": existing_question,
            "draft_difficulty": state.get("draft_difficulty", 3),
            "draft_nuggets": kept_nuggets,
            "route_decision": route,
            "revision_count": state.get("revision_count", 0) + 1,
            "revision_feedback": feedback,
            "cost_usd": state.get("cost_usd", 0.0),
        }

    failed_chunk_ids = {cid for n in failed_nuggets for cid in n.get("chunk_ids", [])}
    preferred_chunks = [c for c in chunks if c.chunk_id not in failed_chunk_ids]
    other_chunks = [c for c in chunks if c.chunk_id in failed_chunk_ids]
    ordered_chunks = [*preferred_chunks, *other_chunks]

    user_prompt = build_draft_user_prompt(
        skill_id=skill_id,
        heading_path=heading_path,
        chunks=ordered_chunks,
        revision_feedback=feedback,
        replacement_count=needed,
        min_replacement_count=min_needed,
        kept_nuggets=[n["text"] for n in kept_nuggets],
        preferred_chunk_ids=[c.chunk_id for c in preferred_chunks],
        existing_question="" if question_flagged else existing_question,
    )
    payload, cost = await deps.llm.generate_json(
        system_prompt=L2_DRAFT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        model_id=deps.config.l2_model_id,
        max_tokens=1536,
    )
    allowed_ids = {c.chunk_id for c in ordered_chunks}
    chunk_map = {c.chunk_id: c.index_text for c in ordered_chunks}
    new_question, difficulty, new_nuggets = _parse_draft_payload(
        payload,
        allowed_ids,
        needed,
        chunk_map=chunk_map,
    )
    kept_texts = {_normalize_for_quote_match(n["text"]) for n in kept_nuggets}
    deduped_new = [
        n for n in new_nuggets if _normalize_for_quote_match(n["text"]) not in kept_texts
    ]
    merged_nuggets = [*kept_nuggets, *deduped_new][: deps.config.max_nuggets]
    final_question = (
        (new_question or existing_question)
        if question_flagged
        else (existing_question or new_question)
    )
    return {
        "chunks": ordered_chunks,
        "draft_question": final_question,
        "draft_difficulty": state.get("draft_difficulty", difficulty),
        "draft_nuggets": merged_nuggets,
        "route_decision": route,
        "revision_count": state.get("revision_count", 0) + 1,
        "revision_feedback": feedback,
        "cost_usd": state.get("cost_usd", 0.0) + cost.estimated_cost_usd,
    }


async def node_store(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Persist verified main card + per-nugget probe & diagnose cards to CardBank."""
    skill_id = state["skill_id"]
    supported = [n for n in state.get("verified_nuggets", []) if n["verdict"] == "supported"]
    if _is_placeholder_question(state.get("draft_question", "")):
        reason = "missing_question"
        return {"status": "dropped", "skip_reason": reason, "drop_reason": reason}
    main_q_issue = check_question_quality(state.get("draft_question", ""))
    if main_q_issue is not None:
        return {"status": "dropped", "skip_reason": main_q_issue, "drop_reason": main_q_issue}
    if len(supported) < deps.config.min_nuggets:
        reason = "fewer_than_min_verified_nuggets"
        return {"status": "dropped", "skip_reason": reason, "drop_reason": reason}

    main_card_id = f"card_{uuid.uuid4().hex[:12]}"
    nugget_models: list[Nugget] = []
    child_cards: list[Card] = []

    for item in supported:
        nugget_id = f"nug_{uuid.uuid4().hex[:12]}"
        importance = (
            NuggetImportance.CORE if item["importance"] == "core" else NuggetImportance.DETAIL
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
        if item["probe_question"] and item.get("probe_verified", True):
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
        if item["diagnose_question"] and item.get("diagnose_verified", True):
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

    raw_metadata = dict(state.get("raw_metadata", {}))
    raw_metadata["evidence_quotes"] = [n.get("evidence_quote", "") for n in supported]
    return {
        "stored_cards": [main_card, *child_cards],
        "route_decision": "store",
        "status": "stored",
        "raw_metadata": raw_metadata,
    }


async def node_drop(state: CardBuildState, deps: CardBuildDeps) -> CardBuildState:
    """Terminal node when a card fails verification or has < min_nuggets."""
    verified = state.get("verified_nuggets", [])
    supported_count = sum(1 for n in verified if n["verdict"] == "supported")
    reason = (
        state.get("drop_reason")
        or state.get("skip_reason")
        or (
            f"dropped_after_verify(supported={supported_count}, "
            f"min={deps.config.min_nuggets}, total={len(verified)})"
        )
    )
    return {
        "route_decision": "drop",
        "status": "dropped",
        "skip_reason": reason,
        "drop_reason": reason,
    }
