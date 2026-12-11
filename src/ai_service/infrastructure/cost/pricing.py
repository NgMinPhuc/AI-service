"""Model pricing table and cost estimation helpers (USD)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """USD pricing per 1,000 input/output tokens or per 1,000 rerank searches."""

    input_per_1k_usd: float = 0.0
    output_per_1k_usd: float = 0.0
    per_1k_searches_usd: float = 0.0


# Configurable defaults aligned with docs/ai/LLM_CALLS.md and Settings defaults.
# Note: AWS MCP was not connected during Plan 003; verify live ap-southeast-1 pricing
# against AWS Bedrock console before production deployment.
DEFAULT_MODEL_PRICING: dict[str, ModelPrice] = {
    "anthropic.claude-haiku-4-5-20251001-v1:0": ModelPrice(
        input_per_1k_usd=0.0010,
        output_per_1k_usd=0.0050,
    ),
    "anthropic.claude-haiku-5-5": ModelPrice(
        input_per_1k_usd=0.0008,
        output_per_1k_usd=0.0040,
    ),
    "anthropic.claude-sonnet-4-6": ModelPrice(
        input_per_1k_usd=0.0030,
        output_per_1k_usd=0.0150,
    ),
    "amazon.nova-pro-v1:0": ModelPrice(
        input_per_1k_usd=0.0008,
        output_per_1k_usd=0.0032,
    ),
    "openai.gpt-oss-120b-1:0": ModelPrice(
        input_per_1k_usd=0.00015,
        output_per_1k_usd=0.00062,
    ),
    "amazon.rerank-v1:0": ModelPrice(
        per_1k_searches_usd=1.0,
    ),
    "cohere.rerank-v3-5:0": ModelPrice(
        per_1k_searches_usd=2.0,
    ),
    "bedrock.guardrail": ModelPrice(
        per_1k_searches_usd=0.75,
    ),
    "jev.noul": ModelPrice(
        per_1k_searches_usd=0.5,
    ),
}

_FALLBACK_PRICE = ModelPrice(input_per_1k_usd=0.0030, output_per_1k_usd=0.0150)


def resolve_price(
    model_id: str,
    pricing: dict[str, ModelPrice] | None = None,
) -> ModelPrice:
    """Look up pricing by exact model_id or suffix match (handles cross-region prefixes)."""
    table = pricing if pricing is not None else DEFAULT_MODEL_PRICING
    if model_id in table:
        return table[model_id]
    for key, price in table.items():
        if model_id.endswith(key):
            return price
    return _FALLBACK_PRICE


def estimate_token_cost_usd(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    pricing: dict[str, ModelPrice] | None = None,
) -> float:
    """Calculate USD cost for a token-billed LLM call."""
    price = resolve_price(model_id, pricing)
    return (
        (max(0, prompt_tokens) / 1000.0) * price.input_per_1k_usd
        + (max(0, completion_tokens) / 1000.0) * price.output_per_1k_usd
    )


def estimate_search_cost_usd(
    model_id: str,
    search_count: int = 1,
    *,
    pricing: dict[str, ModelPrice] | None = None,
) -> float:
    """Calculate USD cost for a search/rerank-billed call."""
    price = resolve_price(model_id, pricing)
    return (max(0, search_count) / 1000.0) * price.per_1k_searches_usd
