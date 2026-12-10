"""Deadline-aware exponential backoff with jitter for AWS Bedrock calls."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Callable
from typing import TypeVar

from botocore.exceptions import BotoCoreError, ClientError

from ai_service.domain.errors import ExternalServiceError

logger = logging.getLogger(__name__)

T = TypeVar("T")

_RETRYABLE_ERROR_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelTimeoutException",
        "RequestTimeout",
        "RequestTimeoutException",
    }
)


def is_retryable_bedrock_error(exc: Exception) -> bool:
    """Return True only for transient throttling/5xx/timeout errors."""
    if isinstance(exc, ClientError):
        err = exc.response.get("Error", {})
        code = str(err.get("Code", ""))
        if code in _RETRYABLE_ERROR_CODES:
            return True
        status = int(exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))
        return status == 429 or status >= 500
    return isinstance(exc, BotoCoreError | TimeoutError | ConnectionError)


async def run_with_deadline_retry(
    fn: Callable[[], T],
    *,
    operation: str,
    model_id: str,
    deadline: float | None = None,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.25,
    max_delay_seconds: float = 4.0,
    min_call_margin_seconds: float = 0.2,
    sleep_fn: Callable[[float], object] = asyncio.sleep,
) -> T:
    """Execute blocking boto3 call in a worker thread with deadline-bounded retries.

    Never falls back silently to another model. Raises ExternalServiceError on failure.
    """
    attempts = max(1, max_attempts)
    last_exc: Exception | None = None

    for attempt in range(1, attempts + 1):
        if deadline is not None and time.monotonic() >= deadline:
            raise ExternalServiceError(
                f"Bedrock {operation} deadline exceeded before attempt {attempt} (model={model_id})"
            ) from last_exc

        try:
            return await asyncio.to_thread(fn)
        except Exception as exc:
            last_exc = exc
            retryable = is_retryable_bedrock_error(exc)
            if not retryable or attempt >= attempts:
                logger.error(
                    "bedrock_call_failed",
                    extra={
                        "operation": operation,
                        "model_id": model_id,
                        "attempt": attempt,
                        "retryable": retryable,
                        "error_type": type(exc).__name__,
                    },
                )
                raise ExternalServiceError(
                    f"Bedrock {operation} failed for model {model_id}"
                ) from exc

            cap = min(max_delay_seconds, base_delay_seconds * (2 ** (attempt - 1)))
            delay = random.uniform(0.0, cap)

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= delay + min_call_margin_seconds:
                    logger.warning(
                        "bedrock_retry_aborted_deadline",
                        extra={
                            "operation": operation,
                            "model_id": model_id,
                            "attempt": attempt,
                            "remaining_ms": int(max(0.0, remaining) * 1000),
                        },
                    )
                    raise ExternalServiceError(
                        f"Bedrock {operation} exceeded deadline during retry (model={model_id})"
                    ) from exc

            logger.warning(
                "bedrock_call_retrying",
                extra={
                    "operation": operation,
                    "model_id": model_id,
                    "attempt": attempt,
                    "delay_ms": int(delay * 1000),
                },
            )
            awaitable = sleep_fn(delay)
            if asyncio.iscoroutine(awaitable):
                await awaitable

    raise ExternalServiceError(f"Bedrock {operation} failed for model {model_id}") from last_exc
