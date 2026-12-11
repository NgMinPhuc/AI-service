"""AWS Bedrock Converse adapter for L3 cross-family nugget verification (default: Nova Pro)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import boto3

from ai_service.domain.errors import ExternalServiceError, ValidationError
from ai_service.domain.models import L3Verdict, TurnCost
from ai_service.infrastructure.bedrock.retry import run_with_deadline_retry
from ai_service.infrastructure.cost.pricing import ModelPrice, estimate_token_cost_usd
from ai_service.infrastructure.cost.tracker import CostTracker, UsageKind, UsageRecord

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an independent factual verifier. Given a rubric nugget and evidence chunks, "
    "determine whether the nugget is strictly supported by the evidence. "
    "Assign verdict: 'supported', 'unsupported', 'contradicted', or 'insufficient'. "
    "Return structured output via the emit_verification tool."
)

_VERIFY_TOOL: dict[str, Any] = {
    "toolSpec": {
        "name": "emit_verification",
        "description": "Return L3 factual verification verdict for a rubric nugget.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": [v.value for v in L3Verdict],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["verdict"],
            }
        },
    }
}

_VERDICT_MAP: dict[str, L3Verdict] = {v.value: v for v in L3Verdict}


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
        region_name: str = "ap-northeast-1",
        model_id: str = "apac.amazon.nova-pro-v1:0",
        pricing: dict[str, ModelPrice] | None = None,
        cost_tracker: CostTracker | None = None,
        boto_client: Any | None = None,
        max_attempts: int = 3,
        max_delay_seconds: float = 4.0,
    ) -> None:
        assert_non_claude_model(model_id)
        self._region_name = region_name
        self._model_id = model_id
        self._pricing = pricing
        self._cost_tracker = cost_tracker
        self._max_attempts = max_attempts
        self._max_delay_seconds = max_delay_seconds
        self._client = boto_client or boto3.client("bedrock-runtime", region_name=region_name)

    @property
    def model_id(self) -> str:
        return self._model_id

    async def verify_nugget(
        self,
        *,
        nugget_text: str,
        evidence_texts: list[str],
        deadline: float | None = None,
        job_id: str | None = None,
    ) -> tuple[L3Verdict, TurnCost]:
        """Verify whether nugget_text is supported by evidence_texts."""
        if not evidence_texts:
            return L3Verdict.UNSUPPORTED, TurnCost(model_id=self._model_id)

        payload = json.dumps(
            {"nugget_text": nugget_text, "evidence_texts": evidence_texts},
            ensure_ascii=False,
        )

        if self._cost_tracker is not None:
            est_in = max(1, (len(_SYSTEM_PROMPT) + len(payload)) // 4)
            est_cost = estimate_token_cost_usd(self._model_id, est_in, 0, pricing=self._pricing)
            await self._cost_tracker.check_budget(estimated_cost_usd=est_cost, job_id=job_id)

        def _invoke() -> dict[str, Any]:
            return dict(
                self._client.converse(
                    modelId=self._model_id,
                    system=[{"text": _SYSTEM_PROMPT}],
                    messages=[{"role": "user", "content": [{"text": payload}]}],
                    toolConfig={
                        "tools": [_VERIFY_TOOL],
                        "toolChoice": {"tool": {"name": "emit_verification"}},
                    },
                    inferenceConfig={"maxTokens": 256},
                )
            )

        started = time.monotonic()
        response = await run_with_deadline_retry(
            _invoke,
            operation="verify_nugget",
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
        turn_cost = TurnCost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=cost_usd,
            latency_ms=latency_ms,
            model_id=self._model_id,
        )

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

        raw_verdict = _extract_verdict(response)
        if raw_verdict is None or raw_verdict not in _VERDICT_MAP:
            logger.error(
                "bedrock_verifier_invalid_verdict",
                extra={"model_id": self._model_id, "raw_verdict": raw_verdict or ""},
            )
            raise ExternalServiceError(
                f"Bedrock verifier returned invalid verdict {raw_verdict!r}"
            )
        logger.info(
            "bedrock_verifier_completed",
            extra={
                "region": self._region_name,
                "model_id": self._model_id,
                "verdict": raw_verdict,
                "latency_ms": latency_ms,
            },
        )
        return _VERDICT_MAP[raw_verdict], turn_cost


def _extract_verdict(response: dict[str, Any]) -> str | None:
    content = response.get("output", {}).get("message", {}).get("content", [])
    for block in content:
        tool_use = block.get("toolUse")
        if isinstance(tool_use, dict) and tool_use.get("name") == "emit_verification":
            tool_input = tool_use.get("input")
            if isinstance(tool_input, dict) and isinstance(tool_input.get("verdict"), str):
                return str(tool_input["verdict"]).strip().lower()
    return None
