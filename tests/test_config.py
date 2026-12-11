"""Tests for Settings configuration and production fake-flag guard."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from ai_service.infrastructure.config import Settings


def test_missing_app_env_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APP_ENV", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_default_settings_dev() -> None:
    cfg = Settings(_env_file=None, APP_ENV="dev")  # type: ignore[call-arg]
    assert cfg.app_env == "dev"
    assert cfg.is_dev is True
    assert cfg.grpc_port == 8103
    assert cfg.embed_dim == 512
    assert cfg.embed_fake is False


def test_fakes_allowed_in_dev() -> None:
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        EMBED_FAKE=True,
        LLM_FAKE=True,
        VERIFIER_FAKE=True,
        RERANK_FAKE=True,
        GUARD_FAKE=True,
    )
    assert cfg.embed_fake is True
    assert cfg.llm_fake is True


@pytest.mark.parametrize("env", ["prod", "production", "staging"])
@pytest.mark.parametrize(
    "flag",
    ["EMBED_FAKE", "LLM_FAKE", "VERIFIER_FAKE", "RERANK_FAKE", "GUARD_FAKE"],
)
def test_fakes_rejected_outside_dev(env: str, flag: str) -> None:
    with pytest.raises(ValidationError, match="forbidden when APP_ENV"):
        Settings(_env_file=None, APP_ENV=env, **{flag: True})  # type: ignore[call-arg]


def test_l1_haiku_and_l2_deepseek_defaults() -> None:
    cfg = Settings(_env_file=None, APP_ENV="dev")  # type: ignore[call-arg]
    assert cfg.claude_fast_model_id == "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert cfg.l1_model_id == "global.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert cfg.card_draft_model_id == "deepseek.v3.2"
    assert cfg.l2_model_id == "deepseek.v3.2"


def test_card_draft_model_id_aliases() -> None:
    cfg1 = Settings(  # type: ignore[call-arg]
        _env_file=None,
        APP_ENV="dev",
        CARD_DRAFT_MODEL_ID="deepseek.v3.2",
    )
    assert cfg1.l2_model_id == "deepseek.v3.2"
    assert cfg1.l1_model_id == "global.anthropic.claude-haiku-4-5-20251001-v1:0"

    cfg2 = Settings(  # type: ignore[call-arg]
        _env_file=None,
        APP_ENV="dev",
        L2_MODEL_ID="qwen.qwen3-235b-a22b-2507-v1:0",
    )
    assert cfg2.card_draft_model_id == "qwen.qwen3-235b-a22b-2507-v1:0"
    assert cfg2.l2_model_id == "qwen.qwen3-235b-a22b-2507-v1:0"
    assert cfg2.l1_model_id == "global.anthropic.claude-haiku-4-5-20251001-v1:0"


@pytest.mark.parametrize("region", ["us-east-1", "eu-west-1", "ap-southeast-1"])
def test_non_sydney_region_rejected(region: str) -> None:
    with pytest.raises(ValidationError, match="ap-southeast-2"):
        Settings(_env_file=None, APP_ENV="dev", AWS_REGION=region)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("field", "model_id"),
    [
        ("CLAUDE_FAST_MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("CLAUDE_FAST_MODEL_ID", "eu.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("CARD_DRAFT_MODEL_ID", "us.deepseek.v3.2"),
        ("CARD_DRAFT_MODEL_ID", "eu.deepseek.v3.2"),
        ("L3_MODEL_ID", "us.openai.gpt-oss-120b-1:0"),
        ("L3_MODEL_ID", "eu.openai.gpt-oss-120b-1:0"),
    ],
)
def test_us_eu_model_prefixes_rejected(field: str, model_id: str) -> None:
    with pytest.raises(ValidationError, match="forbidden cross-region prefix"):
        Settings(_env_file=None, APP_ENV="dev", **{field: model_id})  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "model_id",
    [
        "au.anthropic.claude-haiku-4-5-20251001-v1:0",
        "apac.openai.gpt-oss-120b-1:0",
        "global.anthropic.claude-haiku-4-5-20251001-v1:0",
        "anthropic.claude-haiku-4-5-20251001-v1:0",
    ],
)
def test_au_apac_global_and_bare_models_allowed(model_id: str) -> None:
    cfg = Settings(_env_file=None, APP_ENV="dev", CLAUDE_FAST_MODEL_ID=model_id)  # type: ignore[call-arg]
    assert cfg.claude_fast_model_id == model_id
    assert cfg.aws_region == "ap-southeast-2"
    assert cfg.rerank_model_id == "amazon.rerank-v1:0"


@pytest.mark.parametrize("region", ["us-east-1", "eu-west-1", "ap-southeast-1"])
def test_unsupported_region_rejected(region: str) -> None:
    with pytest.raises(ValidationError, match="AWS_REGION must be one of"):
        Settings(_env_file=None, APP_ENV="dev", AWS_REGION=region)  # type: ignore[call-arg]


def test_sydney_region_with_au_profile_accepted() -> None:
    cfg = Settings(  # type: ignore[call-arg]
        _env_file=None,
        APP_ENV="dev",
        AWS_REGION="ap-southeast-2",
        CLAUDE_FAST_MODEL_ID="au.anthropic.claude-haiku-4-5-20251001-v1:0",
    )
    assert cfg.aws_region == "ap-southeast-2"
