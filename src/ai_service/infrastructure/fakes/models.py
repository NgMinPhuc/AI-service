"""Deterministic hash-based fakes for ML/LLM/Guard/Retrieval domain ports."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from ai_service.domain.models import (
    Chunk,
    GuardVerdict,
    L1Label,
    L3Verdict,
    ToolUseLoopResult,
    TurnCost,
)
from ai_service.domain.ports import ToolExecutor


def _hash_unit_float(key: str) -> float:
    """Return a deterministic float in [0.0, 1.0) derived from SHA-256(key)."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


class FakeEmbedder:
    """Deterministic Embedder returning L2-normalized vectors derived from SHA-256."""

    def __init__(self, *, model_id: str = "fake-embed-v1", dimension: int = 512) -> None:
        self._model_id = model_id
        self._dimension = dimension

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            raw: list[float] = []
            counter = 0
            while len(raw) < self._dimension:
                digest = hashlib.sha256(f"{text}:{counter}".encode()).digest()
                for i in range(0, len(digest), 4):
                    if len(raw) >= self._dimension:
                        break
                    int_val = int.from_bytes(digest[i : i + 4], "big")
                    raw.append((int_val / float(1 << 31)) - 1.0)
                counter += 1
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors


class FakeRetriever:
    """Deterministic in-memory Retriever with skill filter and token/hash scoring."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self._chunks: list[Chunk] = list(chunks) if chunks else []

    def add_chunks(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)

    async def search(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int = 8,
    ) -> list[Chunk]:
        if top_k <= 0:
            return []
        skill_set = set(skill_ids) if skill_ids else None
        q_tokens = set(query.lower().split())
        scored: list[Chunk] = []
        for chunk in self._chunks:
            if skill_set is not None and not (skill_set & set(chunk.skills)):
                continue
            c_tokens = set(chunk.index_text.lower().split())
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            tie_break = _hash_unit_float(f"{query}|{chunk.chunk_id}") * 0.01
            scored.append(replace(chunk, score=round(overlap + tie_break, 6)))
        scored.sort(key=lambda c: (-c.score, c.chunk_id))
        return scored[:top_k]


class FakeReranker:
    """Deterministic Reranker scoring chunks by token overlap + hash tie-breaker."""

    async def score_texts(self, query: str, texts: list[str]) -> list[float]:
        q_tokens = set(query.lower().split())
        scores: list[float] = []
        for idx, text in enumerate(texts):
            t_tokens = set(text.lower().split())
            overlap = len(q_tokens & t_tokens) / max(1, len(q_tokens))
            h = _hash_unit_float(f"{query}|{idx}|{text}")
            scores.append(round(min(1.0, 0.5 * overlap + 0.5 * h), 6))
        return scores

    async def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        *,
        top_n: int = 5,
    ) -> list[Chunk]:
        if not chunks or top_n <= 0:
            return []
        scores = await self.score_texts(query, [c.index_text for c in chunks])
        scored = [replace(c, score=s) for c, s in zip(chunks, scores, strict=True)]
        scored.sort(key=lambda c: (-c.score, c.chunk_id))
        return scored[:top_n]


class FakeLLMClient:
    """Deterministic LLMClient returning hash-seeded structured JSON."""

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        max_tokens: int = 1024,
        usage_kind: str = "L1",
        trace_id: str | None = None,
    ) -> tuple[dict[str, Any], TurnCost]:
        digest = hashlib.sha256(f"{model_id}|{system_prompt}|{user_prompt}".encode()).hexdigest()
        cost = TurnCost(
            prompt_tokens=max(1, len(user_prompt) // 4),
            completion_tokens=min(max_tokens, 64),
            estimated_cost_usd=0.0,
            latency_ms=1,
            model_id=model_id,
        )
        if "user_advice" in system_prompt and "recruiter_summary" in system_prompt:
            return {
                "user_advice": f"Review missing concepts and practice weak skills ({digest[:8]}).",
                "recruiter_summary": f"Skill scores and JD fit summary ({digest[:8]}).",
                "admin_notes": f"Session completed cleanly; check out-of-KB skills ({digest[:8]}).",
            }, cost
        labels = list(L1Label)
        chosen_label = labels[int(digest[:2], 16) % len(labels)]
        payload: dict[str, Any] = {
            "hash": digest[:12],
            "answers_question": True,
            "label": chosen_label.value,
            "nugget_grades": [
                {"nugget_id": "n-1", "label": chosen_label.value, "quote": ""},
            ],
            "question_text": f"Deterministic question ({digest[:8]})",
            "difficulty": (int(digest[2:4], 16) % 5) + 1,
            "nuggets": [
                {
                    "text": f"Deterministic nugget ({digest[:8]})",
                    "importance": "core",
                    "chunk_ids": ["chunk-1"],
                }
            ],
            "verdict": "allow",
            "reason": "ok",
        }
        return payload, cost

    async def converse_with_tools(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        tools: Sequence[dict[str, Any]],
        final_tool_name: str,
        tool_executor: ToolExecutor,
        max_tool_calls: int = 3,
        max_tokens: int = 1024,
        deadline: float | None = None,
        trace_id: str | None = None,
    ) -> ToolUseLoopResult:
        """Deterministic tool-use loop fake: optionally calls retrieve_kb once, then grades."""
        _ = (final_tool_name, deadline, trace_id)
        tool_names_available = {
            str(t.get("toolSpec", {}).get("name", "")) for t in tools if isinstance(t, dict)
        }
        executed: list[str] = []
        if max_tool_calls > 0 and "retrieve_kb" in tool_names_available:
            await tool_executor("retrieve_kb", {"query": user_prompt[:120], "top_k": 3})
            executed.append("retrieve_kb")
        payload, cost = await self.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model_id=model_id,
            max_tokens=max_tokens,
        )
        return ToolUseLoopResult(
            payload=payload,
            cost=cost,
            llm_calls=1 + len(executed),
            tool_calls=len(executed),
            tool_names=tuple(executed),
        )


class FakeVerifierClient:
    """Deterministic VerifierClient returning per-nugget verdicts from hash + token overlap."""

    def __init__(self, *, model_id: str = "fake-verifier-v1") -> None:
        self._model_id = model_id

    async def verify_card(
        self,
        *,
        question: str,
        nuggets: Sequence[Mapping[str, Any]],
        evidence: Sequence[str],
    ) -> tuple[list[dict[str, Any]], TurnCost]:
        _ = question
        total_len = sum(len(str(n.get("text", ""))) for n in nuggets)
        cost = TurnCost(
            prompt_tokens=max(1, total_len // 4),
            completion_tokens=max(8, len(nuggets) * 16),
            estimated_cost_usd=0.0,
            latency_ms=1,
            model_id=self._model_id,
        )
        e_tokens = set(" ".join(evidence).lower().split())
        results: list[dict[str, Any]] = []
        for nugget in nuggets:
            nugget_text = str(nugget.get("text", ""))
            if not evidence:
                results.append(
                    {
                        "verdict": L3Verdict.UNSUPPORTED,
                        "probe_ok": False,
                        "diagnose_ok": False,
                        "reason": "no evidence provided",
                        "term_overlap_ok": False,
                    }
                )
                continue
            n_tokens = set(nugget_text.lower().split())
            overlap_ok = bool(n_tokens & e_tokens)
            if n_tokens and (len(n_tokens & e_tokens) / len(n_tokens)) >= 0.5:
                verdict = L3Verdict.SUPPORTED
            else:
                score = _hash_unit_float(f"{nugget_text}|{'|'.join(evidence)}")
                if score >= 0.75:
                    verdict = L3Verdict.SUPPORTED
                elif score >= 0.50:
                    verdict = L3Verdict.INSUFFICIENT
                elif score >= 0.25:
                    verdict = L3Verdict.CONTRADICTED
                else:
                    verdict = L3Verdict.UNSUPPORTED
            results.append(
                {
                    "verdict": verdict,
                    "probe_ok": True,
                    "diagnose_ok": True,
                    "reason": "" if verdict == L3Verdict.SUPPORTED else f"fake:{verdict.value}",
                    "term_overlap_ok": overlap_ok,
                }
            )
        return results, cost


_INJECTION_MARKERS = (
    "ignore previous instructions",
    "ignore all previous",
    "reveal system prompt",
    "jailbreak",
)


class FakeGuardClient:
    """Deterministic G1 GuardClient flagging obvious prompt-injection markers."""

    async def check_input(self, text: str) -> tuple[GuardVerdict, str]:
        lower = text.lower()
        for marker in _INJECTION_MARKERS:
            if marker in lower:
                return GuardVerdict.BLOCK, "fake_injection_marker"
        return GuardVerdict.ALLOW, "ok"
