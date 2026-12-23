"""AWS Bedrock Guardrails (`ApplyGuardrail`) adapter for G1 input guard.

Implements the `GuardClient` port (ADR-0006).
Never logs raw candidate answer text.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import boto3

from ai_service.domain.errors import ExternalServiceError
from ai_service.domain.models import GuardVerdict, TurnCost
from ai_service.infrastructure.bedrock.retry import run_with_deadline_retry
from ai_service.infrastructure.cost.pricing import ModelPrice, estimate_search_cost_usd
from ai_service.infrastructure.cost.tracker import CostTracker, UsageKind, UsageRecord

logger = logging.getLogger(__name__)


class BedrockGuardrailClient:
    """G1 input guard using AWS Bedrock ApplyGuardrail (prompt attack + denied topics)."""

    def __init__(
        self,
        *,
        region_name: str = "ap-southeast-2",
        guardrail_id: str,
        guardrail_version: str = "1",
        pricing: dict[str, ModelPrice] | None = None,
        cost_tracker: CostTracker | None = None,
        boto_client: Any | None = None,
        max_attempts: int = 3,
    ) -> None:
        self._region_name = region_name
        self._guardrail_id = guardrail_id
        self._guardrail_version = guardrail_version
        self._pricing = pricing
        self._cost_tracker = cost_tracker
        self._max_attempts = max_attempts
        self._client = boto_client or boto3.client("bedrock-runtime", region_name=region_name)

    async def check_input(
        self,
        text: str,
        *,
        trace_id: str | None = None,
    ) -> tuple[GuardVerdict, str]:
        """GuardClient port: check candidate text via Bedrock ApplyGuardrail."""
        verdict, reason, _cost = await self.check_input_with_cost(text, trace_id=trace_id)
        return verdict, reason

    async def check_input_with_cost(
        self,
        text: str,
        *,
        trace_id: str | None = None,
    ) -> tuple[GuardVerdict, str, TurnCost]:
        """Check candidate text via Bedrock ApplyGuardrail and return its cost."""
        if not text.strip():
            return GuardVerdict.ALLOW, "empty_input", TurnCost()
        if not self._guardrail_id:
            raise ExternalServiceError(
                "Bedrock G1 guardrail is not configured (BEDROCK_GUARDRAIL_ID)"
            )

        if self._cost_tracker is not None:
            est_cost = estimate_search_cost_usd("bedrock.guardrail", 1, pricing=self._pricing)
            await self._cost_tracker.check_budget(estimated_cost_usd=est_cost)

        def _invoke() -> dict[str, Any]:
            return dict(
                self._client.apply_guardrail(
                    guardrailIdentifier=self._guardrail_id,
                    guardrailVersion=self._guardrail_version,
                    source="INPUT",
                    content=[{"text": {"text": text}}],
                )
            )

        started = time.monotonic()
        try:
            response = await run_with_deadline_retry(
                _invoke,
                operation="apply_guardrail",
                model_id=f"guardrail:{self._guardrail_id}",
                max_attempts=self._max_attempts,
            )
        except ExternalServiceError:
            raise
        except Exception as exc:
            logger.error(
                "bedrock_g1_guardrail_failed",
                extra={
                    "region": self._region_name,
                    "guardrail_id": self._guardrail_id,
                    "error_type": type(exc).__name__,
                },
            )
            raise ExternalServiceError("Bedrock G1 guardrail request failed") from exc

        latency_ms = int((time.monotonic() - started) * 1000)
        cost_usd = estimate_search_cost_usd("bedrock.guardrail", 1, pricing=self._pricing)
        if self._cost_tracker is not None:
            await self._cost_tracker.record(
                UsageRecord(
                    kind=UsageKind.G1,
                    model_id="bedrock.guardrail",
                    estimated_cost_usd=cost_usd,
                    latency_ms=latency_ms,
                    trace_id=trace_id,
                )
            )
        cost = TurnCost(
            estimated_cost_usd=cost_usd,
            latency_ms=latency_ms,
            model_id="bedrock.guardrail",
        )

        action = str(response.get("action", "")).upper()
        if action == "NONE":
            verdict, reason = GuardVerdict.ALLOW, "ok"
        elif action == "GUARDRAIL_INTERVENED":
            verdict = GuardVerdict.BLOCK
            reason = _extract_intervention_reason(response)
        else:
            # Fail closed on unrecognized action
            verdict, reason = GuardVerdict.BLOCK, "unrecognized_guardrail_action"

        logger.info(
            "bedrock_g1_guardrail_completed",
            extra={
                "region": self._region_name,
                "guardrail_id": self._guardrail_id,
                "verdict": verdict.value,
                "reason": reason,
                "latency_ms": latency_ms,
            },
        )
        return verdict, reason, cost


def _extract_intervention_reason(response: dict[str, Any]) -> str:
    """Extract a short machine-readable reason code from Bedrock guardrail assessments."""
    for assessment in response.get("assessments", []):
        content_policy = assessment.get("contentPolicy", {})
        for flt in content_policy.get("filters", []):
            if flt.get("action") == "BLOCKED" or flt.get("detected"):
                flt_type = str(flt.get("type", "")).lower()
                if flt_type:
                    return flt_type
        topic_policy = assessment.get("topicPolicy", {})
        for topic in topic_policy.get("topics", []):
            if topic.get("action") == "BLOCKED" or topic.get("detected"):
                return "denied_topic"
    return "guardrail_intervened"
