"""AWS Bedrock adapters (Claude L1/L2, cross-family L3 verifier, Cohere Rerank 3.5)."""

from ai_service.infrastructure.bedrock.claude import (
    BedrockClaudeClient,
    CardDraft,
    CardNuggetDraft,
    DraftCardInput,
    GradeInput,
    GradeNuggetSpec,
    GradeResult,
    NuggetGradeOutput,
    ReviseCardInput,
)
from ai_service.infrastructure.bedrock.reranker import CohereReranker
from ai_service.infrastructure.bedrock.retry import (
    is_retryable_bedrock_error,
    run_with_deadline_retry,
)
from ai_service.infrastructure.bedrock.verifier import (
    BedrockVerifierClient,
    assert_non_claude_model,
)

__all__ = [
    "BedrockClaudeClient",
    "BedrockVerifierClient",
    "CardDraft",
    "CardNuggetDraft",
    "CohereReranker",
    "DraftCardInput",
    "GradeInput",
    "GradeNuggetSpec",
    "GradeResult",
    "NuggetGradeOutput",
    "ReviseCardInput",
    "assert_non_claude_model",
    "is_retryable_bedrock_error",
    "run_with_deadline_retry",
]
