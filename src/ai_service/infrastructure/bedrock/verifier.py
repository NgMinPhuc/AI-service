"""AWS Bedrock Converse adapter for L3 cross-family card verification (default: gpt-oss-120b)."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from typing import Any

import boto3

from ai_service.domain.errors import ExternalServiceError, ValidationError
from ai_service.domain.models import L3Verdict, TurnCost
from ai_service.infrastructure.bedrock.retry import run_with_deadline_retry
from ai_service.infrastructure.cost.pricing import ModelPrice, estimate_token_cost_usd
from ai_service.infrastructure.cost.tracker import CostTracker, UsageKind, UsageRecord

logger = logging.getLogger(__name__)

DEFAULT_VERIFIER_MODEL_ID = "openai.gpt-oss-120b-1:0"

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

_SYSTEM_PROMPT = (
    "You are an independent factual verifier for technical interview rubric cards. "
    "Given an interview question, a list of rubric nuggets (each with optional probe_question "
    "and diagnose_question), and evidence chunks, verify ALL nuggets in one response.\n"
    "Rules:\n"
    "- Nugget verdict:\n"
    "  * 'supported': the evidence chunks explicitly state the nugget's claim.\n"
    "  * 'contradicted': the evidence chunks directly contradict the nugget.\n"
    "  * 'unsupported': the evidence chunks do not state or support the nugget.\n"
    "  * 'insufficient': the evidence chunks are too vague or incomplete to verify the nugget.\n"
    "- probe_ok / diagnose_ok (boolean):\n"
    "  * true if the question is answerable from the evidence chunks and on-point for the nugget "
    "(no formal proof required; if the question is empty, return true).\n"
    "  * false if the question is off-topic or unanswerable from the evidence.\n"
    "  * A bad probe_question or diagnose_question must NEVER downgrade the nugget verdict.\n"
    "- reason: brief explanation (especially when verdict != 'supported' or "
    "probe_ok/diagnose_ok is false).\n"
    "Return one result per nugget in the exact same order via the emit_card_verification tool."
)

_VERIFY_CARD_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "emit_card_verification",
        "description": "Return L3 factual verification verdicts for all nuggets of a card.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "results": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "index": {"type": "integer"},
                                "verdict": {
                                    "type": "string",
                                    "enum": [v.value for v in L3Verdict],
                                },
                                "probe_ok": {"type": "boolean"},
                                "diagnose_ok": {"type": "boolean"},
                                "reason": {"type": "string"},
                            },
                            "required": ["verdict", "probe_ok", "diagnose_ok", "reason"],
                        },
                    }
                },
                "required": ["results"],
            }
        },
    }
}

_VERDICT_MAP: dict[str, L3Verdict] = {v.value: v for v in L3Verdict}


def _extract_terms(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(text)
        if tok.lower() not in _STOPWORDS
    }


def _has_term_overlap(nugget_text: str, evidence_texts: Sequence[str]) -> bool:
    nugget_terms = _extract_terms(nugget_text)
    if not nugget_terms:
        return False
    evidence_terms: set[str] = set()
    for text in evidence_texts:
        evidence_terms.update(_extract_terms(text))
    return bool(nugget_terms & evidence_terms)


def assert_non_claude_model(model_id: str) -> None:
    """Enforce cross-family invariant: L3 must not belong to the Claude/Anthropic family."""
    lower = model_id.strip().lower()
    if not lower:
        raise ValidationError("L3 verifier model_id must not be empty")
    if "claude" in lower or "anthropic" in lower:
        raise ValidationError(
            f"L3 verifier model_id {model_id!r} must not be from the Claude/Anthropic family"
        )


class BedrockVerifierClient:
    """L3 verifier implementing VerifierClient using a non-Claude Bedrock model."""

    def __init__(
        self,
        *,
        region_name: str = "ap-southeast-2",
        model_id: str = DEFAULT_VERIFIER_MODEL_ID,
        pricing: dict[str, ModelPrice] | None = None,
        cost_tracker: CostTracker | None = None,
        boto_client: Any | None = None,
        max_attempts: int = 3,
        max_delay_seconds: float = 4.0,
        max_tokens: int = 4096,
    ) -> None:
        assert_non_claude_model(model_id)
        self._region_name = region_name
        self._model_id = model_id
        self._pricing = pricing
        self._cost_tracker = cost_tracker
        self._max_attempts = max_attempts
        self._max_delay_seconds = max_delay_seconds
        self._max_tokens = max_tokens
        self._client = boto_client or boto3.client("bedrock-runtime", region_name=region_name)

    @property
    def model_id(self) -> str:
        return self._model_id

    async def verify_card(
        self,
        *,
        question: str,
        nuggets: Sequence[Mapping[str, Any]],
        evidence: Sequence[str],
        deadline: float | None = None,
        job_id: str | None = None,
    ) -> tuple[list[dict[str, Any]], TurnCost]:
        """Verify all nuggets, probes, and diagnoses of a card in ONE Converse call."""
        if not nuggets:
            return [], TurnCost(model_id=self._model_id)

        if not evidence:
            return (
                [
                    {
                        "verdict": L3Verdict.UNSUPPORTED,
                        "probe_ok": False,
                        "diagnose_ok": False,
                        "reason": "no evidence provided",
                        "term_overlap_ok": False,
                    }
                    for _ in nuggets
                ],
                TurnCost(model_id=self._model_id),
            )

        nugget_items: list[dict[str, Any]] = []
        for idx, n in enumerate(nuggets):
            item: dict[str, Any] = {
                "index": idx,
                "text": str(n.get("text", "")),
                "probe_question": str(n.get("probe_question", "")),
                "diagnose_question": str(n.get("diagnose_question", "")),
            }
            quote = str(n.get("evidence_quote", "")).strip()
            if quote:
                item["evidence_quote"] = quote
            nugget_items.append(item)
        payload = json.dumps(
            {
                "question": question,
                "nuggets": nugget_items,
                "evidence": list(evidence),
            },
            ensure_ascii=False,
        )

        current_max_tokens = self._max_tokens
        doubled_for_max_tokens = False

        def _invoke() -> dict[str, Any]:
            return dict(
                self._client.converse(
                    modelId=self._model_id,
                    system=[{"text": _SYSTEM_PROMPT}],
                    messages=[{"role": "user", "content": [{"text": payload}]}],
                    toolConfig={
                        "tools": [_VERIFY_CARD_TOOL],
                        "toolChoice": {"tool": {"name": "emit_card_verification"}},
                    },
                    inferenceConfig={"maxTokens": current_max_tokens},
                )
            )

        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_cost_usd = 0.0
        total_latency_ms = 0
        parsed: list[dict[str, Any]] | None = None
        last_error = "missing emit_card_verification tool output"

        attempt = 0
        max_parse_attempts = max(1, self._max_attempts)
        while attempt < max_parse_attempts:
            attempt += 1
            if self._cost_tracker is not None:
                est_in = max(1, (len(_SYSTEM_PROMPT) + len(payload)) // 4)
                est_cost = estimate_token_cost_usd(
                    self._model_id, est_in, 0, pricing=self._pricing
                )
                await self._cost_tracker.check_budget(
                    estimated_cost_usd=est_cost, job_id=job_id
                )

            started = time.monotonic()
            response = await run_with_deadline_retry(
                _invoke,
                operation="verify_card",
                model_id=self._model_id,
                deadline=deadline,
                max_attempts=self._max_attempts,
                max_delay_seconds=self._max_delay_seconds,
            )
            latency_ms = int((time.monotonic() - started) * 1000)

            usage = response.get("usage", {})
            prompt_tokens = int(usage.get("inputTokens", 0))
            completion_tokens = int(usage.get("outputTokens", 0))
            cost_usd = estimate_token_cost_usd(
                self._model_id, prompt_tokens, completion_tokens, pricing=self._pricing
            )
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_cost_usd += cost_usd
            total_latency_ms += latency_ms

            if self._cost_tracker is not None:
                await self._cost_tracker.record(
                    UsageRecord(
                        kind=UsageKind.L3,
                        model_id=self._model_id,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        estimated_cost_usd=cost_usd,
                        latency_ms=latency_ms,
                        job_id=job_id,
                    )
                )

            stop_reason = str(response.get("stopReason", ""))
            parsed, err = _extract_card_results(response, expected_count=len(nuggets))
            if parsed is not None:
                break
            last_error = (
                f"{err or 'malformed verifier output'} "
                f"(stopReason={stop_reason or 'unknown'})"
            )
            logger.warning(
                "bedrock_verifier_malformed_output",
                extra={
                    "model_id": self._model_id,
                    "attempt": attempt,
                    "stop_reason": stop_reason,
                    "max_tokens": current_max_tokens,
                    "error": last_error,
                },
            )
            if stop_reason == "max_tokens" and not doubled_for_max_tokens:
                doubled_for_max_tokens = True
                current_max_tokens = self._max_tokens * 2
                if attempt >= max_parse_attempts:
                    max_parse_attempts = attempt + 1

        if parsed is None:
            logger.error(
                "bedrock_verifier_invalid_verdict",
                extra={"model_id": self._model_id, "error": last_error},
            )
            raise ExternalServiceError(
                f"Bedrock verifier returned invalid card verification: {last_error}"
            )

        results: list[dict[str, Any]] = []
        for item, raw_nugget in zip(parsed, nuggets, strict=True):
            nugget_text = str(raw_nugget.get("text", ""))
            probe_q = str(raw_nugget.get("probe_question", "")).strip()
            diag_q = str(raw_nugget.get("diagnose_question", "")).strip()
            term_ok = _has_term_overlap(nugget_text, evidence)
            results.append(
                {
                    "verdict": item["verdict"],
                    "probe_ok": True if not probe_q else bool(item["probe_ok"]),
                    "diagnose_ok": True if not diag_q else bool(item["diagnose_ok"]),
                    "reason": str(item.get("reason", "")).strip(),
                    "term_overlap_ok": term_ok,
                }
            )

        turn_cost = TurnCost(
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            estimated_cost_usd=total_cost_usd,
            latency_ms=total_latency_ms,
            model_id=self._model_id,
        )
        logger.info(
            "bedrock_verifier_completed",
            extra={
                "region": self._region_name,
                "model_id": self._model_id,
                "nugget_count": len(results),
                "latency_ms": total_latency_ms,
            },
        )
        return results, turn_cost


def _extract_card_results(
    response: dict[str, Any],
    *,
    expected_count: int,
) -> tuple[list[dict[str, Any]] | None, str | None]:
    content = response.get("output", {}).get("message", {}).get("content", [])
    tool_input: Any = None
    for block in content:
        if not isinstance(block, dict) or "reasoningContent" in block:
            continue
        tool_use = block.get("toolUse")
        if isinstance(tool_use, dict) and tool_use.get("name") == "emit_card_verification":
            tool_input = tool_use.get("input")
            break

    if isinstance(tool_input, str):
        try:
            tool_input = json.loads(tool_input)
        except json.JSONDecodeError as exc:
            return None, f"malformed JSON in tool input: {exc}"

    if not isinstance(tool_input, dict):
        return None, "missing emit_card_verification tool input"

    raw_results = tool_input.get("results")
    if not isinstance(raw_results, list) or len(raw_results) != expected_count:
        got = len(raw_results) if isinstance(raw_results, list) else type(raw_results).__name__
        return None, f"expected {expected_count} results, got {got}"

    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_results):
        if not isinstance(entry, dict):
            return None, f"result[{idx}] is not an object"
        raw_verdict = entry.get("verdict")
        if not isinstance(raw_verdict, str):
            return None, f"result[{idx}].verdict is missing"
        verdict_key = raw_verdict.strip().lower()
        if verdict_key not in _VERDICT_MAP:
            return None, f"result[{idx}].verdict invalid: {raw_verdict!r}"
        probe_ok = entry.get("probe_ok")
        diagnose_ok = entry.get("diagnose_ok")
        if not isinstance(probe_ok, bool) or not isinstance(diagnose_ok, bool):
            return None, f"result[{idx}] probe_ok/diagnose_ok must be booleans"
        reason = entry.get("reason", "")
        if not isinstance(reason, str):
            reason = str(reason)
        normalized.append(
            {
                "verdict": _VERDICT_MAP[verdict_key],
                "probe_ok": probe_ok,
                "diagnose_ok": diagnose_ok,
                "reason": reason,
            }
        )
    return normalized, None
