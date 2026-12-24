"""Application configuration via environment variables (pydantic-settings)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RerankProvider(StrEnum):
    """Reranker backend selection."""

    BEDROCK = "bedrock"
    LOCAL = "local"
    FAKE = "fake"


# Sydney deployment (SCP-locked to ap-southeast-2, self-hosted rerank, ADR-0008).
ALLOWED_AWS_REGIONS = frozenset({"ap-southeast-2"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = Field(..., min_length=1, alias="APP_ENV")
    grpc_port: int = Field(default=8103, alias="GRPC_PORT")
    database_url: str = Field(
        default="postgresql://ai_app:dev_ai_pw@localhost:5432/ai",
        alias="DATABASE_URL",
    )
    identity_grpc_addr: str = Field(default="localhost:8101", alias="IDENTITY_GRPC_ADDR")
    jwt_expected_issuer: str = Field(default="", alias="JWT_EXPECTED_ISSUER")
    jwt_expected_audience: str = Field(default="", alias="JWT_EXPECTED_AUDIENCE")

    skills_taxonomy_path: Path = Field(
        default=Path("taxonomy/skills.yaml"),
        alias="SKILLS_TAXONOMY_PATH",
    )
    migrations_dir: Path = Field(
        default=Path("migrations"),
        alias="MIGRATIONS_DIR",
    )

    # AWS Bedrock models (L1 Haiku, L2 DeepSeek V3.2, L3 gpt-oss-120b verifier, Rerank, Guardrails)
    aws_region: str = Field(default="ap-southeast-2", alias="AWS_REGION")
    claude_fast_model_id: str = Field(
        default="global.anthropic.claude-haiku-4-5-20251001-v1:0",
        validation_alias=AliasChoices("CLAUDE_FAST_MODEL_ID", "L1_MODEL_ID"),
    )
    card_draft_model_id: str = Field(
        default="deepseek.v3.2",
        validation_alias=AliasChoices("CARD_DRAFT_MODEL_ID", "L2_MODEL_ID"),
    )
    l3_model_id: str = Field(
        default="openai.gpt-oss-120b-1:0",
        validation_alias=AliasChoices("VERIFIER_MODEL_ID", "L3_MODEL_ID"),
    )
    rerank_model_id: str = Field(default="amazon.rerank-v1:0", alias="RERANK_MODEL_ID")
    rerank_provider: RerankProvider = Field(
        default=RerankProvider.BEDROCK,
        alias="RERANK_PROVIDER",
    )
    rerank_model_path: str = Field(
        default="/models/bge-reranker-v2-m3",
        alias="RERANK_MODEL_PATH",
    )
    rerank_max_length: int = Field(
        default=256,
        alias="RERANK_MAX_LENGTH",
        ge=64,
        le=512,
    )
    rerank_batch_size: int = Field(
        default=16,
        alias="RERANK_BATCH_SIZE",
        ge=1,
    )
    rerank_dtype: Literal["auto", "float32", "bfloat16"] = Field(
        default="auto",
        alias="RERANK_DTYPE",
    )

    # AWS Bedrock Guardrails (G1 input guard)
    bedrock_guardrail_id: str = Field(default="", alias="BEDROCK_GUARDRAIL_ID")
    bedrock_guardrail_version: str = Field(default="1", alias="BEDROCK_GUARDRAIL_VERSION")

    # Self-hosted embedding model (local path or HuggingFace repo ID cached in volume)
    embed_model_path: str = Field(
        default="Qwen/Qwen3-Embedding-0.6B",
        alias="EMBED_MODEL_PATH",
    )
    embed_dim: int = Field(default=512, alias="EMBED_DIM", ge=1)
    embed_bulk_batch_size: int = Field(default=4, alias="EMBED_BULK_BATCH_SIZE", ge=1)

    # Policy & retrieval thresholds (tau, tau_off, theta, k)
    policy_tau: float = Field(default=0.65, alias="POLICY_TAU", ge=0.0, le=1.0)
    # Measured reranker gap: max truly off-topic score 0.016 vs real answers >= 0.059..0.784.
    policy_tau_off: float = Field(default=0.05, alias="POLICY_TAU_OFF", ge=0.0, le=1.0)
    policy_theta: float = Field(default=0.50, alias="POLICY_THETA", ge=0.0, le=1.0)
    retrieval_top_k: int = Field(default=8, alias="RETRIEVAL_TOP_K", ge=1)
    # Online retrieval mode: "workflow" (default) or "agent" (A17 bounded tool-use variant)
    retrieval_mode: Literal["workflow", "agent"] = Field(
        default="workflow",
        alias="RETRIEVAL_MODE",
    )
    agent_max_tool_calls: int = Field(default=3, alias="AGENT_MAX_TOOL_CALLS", ge=0, le=3)
    agent_timeout_seconds: float = Field(
        default=30.0,
        alias="AGENT_TIMEOUT_SECONDS",
        gt=0.0,
    )

    # Daily LLM cost ceiling (USD, enforced per UTC day)
    llm_daily_budget_usd: float = Field(default=10.0, alias="LLM_DAILY_BUDGET_USD", ge=0.0)

    # Deterministic fake adapters (only allowed when APP_ENV == "dev")
    embed_fake: bool = Field(default=False, alias="EMBED_FAKE")
    llm_fake: bool = Field(default=False, alias="LLM_FAKE")
    verifier_fake: bool = Field(default=False, alias="VERIFIER_FAKE")
    rerank_fake: bool = Field(default=False, alias="RERANK_FAKE")
    guard_fake: bool = Field(default=False, alias="GUARD_FAKE")

    # Observability
    otel_exporter_otlp_endpoint: str = Field(default="", alias="OTEL_EXPORTER_OTLP_ENDPOINT")
    otel_service_name: str = Field(default="ai-service", alias="OTEL_SERVICE_NAME")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def effective_rerank_provider(self) -> RerankProvider:
        """Resolve reranker provider with backward-compatible RERANK_FAKE override."""
        if self.rerank_fake:
            return RerankProvider.FAKE
        return self.rerank_provider

    @property
    def is_dev(self) -> bool:
        return self.app_env.strip().lower() == "dev"

    @property
    def l1_model_id(self) -> str:
        return self.claude_fast_model_id

    @property
    def l2_model_id(self) -> str:
        return self.card_draft_model_id

    @property
    def verifier_model_id(self) -> str:
        return self.l3_model_id

    @model_validator(mode="after")
    def _validate_bedrock_region_and_profiles(self) -> Settings:
        if self.aws_region.strip() not in ALLOWED_AWS_REGIONS:
            raise ValueError(
                f"AWS_REGION must be one of {sorted(ALLOWED_AWS_REGIONS)}, got {self.aws_region!r}"
            )
        for field_name, model_id in (
            ("CLAUDE_FAST_MODEL_ID", self.claude_fast_model_id),
            ("CARD_DRAFT_MODEL_ID", self.card_draft_model_id),
            ("L3_MODEL_ID", self.l3_model_id),
        ):
            lower = model_id.strip().lower()
            if lower.startswith(("us.", "eu.", "jp.")):
                raise ValueError(
                    f"{field_name}={model_id!r} uses a forbidden cross-region prefix "
                    "(only au., apac., global., or bare in-region model IDs are allowed)"
                )
        return self

    @model_validator(mode="after")
    def _reject_fakes_outside_dev(self) -> Settings:
        if not self.is_dev:
            enabled_fakes = [
                name
                for name, enabled in (
                    ("EMBED_FAKE", self.embed_fake),
                    ("LLM_FAKE", self.llm_fake),
                    ("VERIFIER_FAKE", self.verifier_fake),
                    ("RERANK_FAKE", self.rerank_fake),
                    ("RERANK_PROVIDER=fake", self.rerank_provider == RerankProvider.FAKE),
                    ("GUARD_FAKE", self.guard_fake),
                )
                if enabled
            ]
            if enabled_fakes:
                flags = ", ".join(enabled_fakes)
                raise ValueError(
                    f"Fake flags ({flags}) are forbidden when APP_ENV={self.app_env!r} (dev only)"
                )
        return self
