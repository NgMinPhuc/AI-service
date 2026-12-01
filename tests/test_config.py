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
