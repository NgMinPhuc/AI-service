"""Unit tests for LocalCrossEncoderReranker, reranker config, and provider wiring."""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import pytest
from pydantic import ValidationError

from ai_service.domain.models import Chunk
from ai_service.domain.ports import Reranker
from ai_service.infrastructure.bedrock.reranker import CohereReranker
from ai_service.infrastructure.config import RerankProvider, Settings
from ai_service.infrastructure.fakes import FakeReranker
from ai_service.infrastructure.rerank import LocalCrossEncoderReranker, build_reranker


def _chunk(
    chunk_id: str,
    text: str,
    *,
    heading_path: str = "",
) -> Chunk:
    index_text = f"{heading_path}\n{text}" if heading_path else text
    return Chunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        parent_id="parent-1",
        index_text=index_text,
        heading_path=heading_path,
        skills=("backend.sql",),
        score=0.0,
    )


class _MockCrossEncoder:
    """Fake sentence_transformers.CrossEncoder returning deterministic raw logits."""

    def __init__(self, logits: list[float] | dict[str, float]) -> None:
        self._logits = logits
        self.calls: list[tuple[list[tuple[str, str]], int, bool]] = []

    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int = 16,
        show_progress_bar: bool = False,
    ) -> list[float]:
        self.calls.append((list(pairs), batch_size, show_progress_bar))
        if isinstance(self._logits, dict):
            return [self._logits[text] for _, text in pairs]
        return list(self._logits[: len(pairs)])


@pytest.mark.asyncio
async def test_local_reranker_orders_descending_and_applies_top_n() -> None:
    chunks = [
        _chunk("c1", "low relevance", heading_path="Intro"),
        _chunk("c2", "high relevance", heading_path="Indexes > B-Tree"),
        _chunk("c3", "mid relevance", heading_path="Basics"),
    ]
    mock_model = _MockCrossEncoder(
        logits={
            chunks[0].index_text: -3.0,
            chunks[1].index_text: 2.5,
            chunks[2].index_text: 0.0,
        }
    )
    reranker: Reranker = LocalCrossEncoderReranker(
        model_path="/models/bge-reranker-v2-m3",
        model=mock_model,
    )

    result = await reranker.rerank("how does b-tree index work?", chunks, top_n=2)

    assert [c.chunk_id for c in result] == ["c2", "c3"]
    assert result[0].score > result[1].score
    for c in result:
        assert 0.0 <= c.score <= 1.0
    assert math.isclose(result[0].score, 1.0 / (1.0 + math.exp(-2.5)), rel_tol=1e-6)
    assert math.isclose(result[1].score, 0.5, rel_tol=1e-6)

    # Verify chunk.index_text (heading_path + text) was sent length-ordered to CrossEncoder.predict
    assert len(mock_model.calls) == 1
    pairs, batch_size, show_progress_bar = mock_model.calls[0]
    assert batch_size == 16
    assert show_progress_bar is False
    expected_sorted = sorted(chunks, key=lambda c: len(c.index_text))
    assert pairs == [("how does b-tree index work?", c.index_text) for c in expected_sorted]
    assert any("Indexes > B-Tree" in text for _, text in pairs)


@pytest.mark.asyncio
async def test_local_reranker_score_texts_preserves_original_order_and_deregisters() -> None:
    from ai_service.infrastructure.cpu_priority import CpuPriorityGate

    texts = ["very long passage text here", "a", "medium text"]
    logits_by_text = {
        "very long passage text here": 3.0,
        "a": -2.0,
        "medium text": 0.0,
    }
    gate = CpuPriorityGate()
    mock_model = _MockCrossEncoder(logits=logits_by_text)
    reranker = LocalCrossEncoderReranker(model=mock_model, priority_gate=gate)

    scores = await reranker.score_texts("query", texts)

    assert len(scores) == 3
    assert scores[0] > scores[2] > scores[1]
    assert [t for _, t in mock_model.calls[0][0]] == [
        "a",
        "medium text",
        "very long passage text here",
    ]
    assert gate.interactive_count == 0


@pytest.mark.asyncio
async def test_local_reranker_exception_deregisters_priority_gate() -> None:
    from ai_service.infrastructure.cpu_priority import CpuPriorityGate

    class _FailingModel:
        def predict(
            self,
            pairs: list[tuple[str, str]],
            *,
            batch_size: int = 16,
            show_progress_bar: bool = False,
        ) -> list[float]:
            raise RuntimeError("boom")

    gate = CpuPriorityGate()
    reranker = LocalCrossEncoderReranker(model=_FailingModel(), priority_gate=gate)

    with pytest.raises(RuntimeError, match="boom"):
        await reranker.score_texts("q", ["text"])

    assert gate.interactive_count == 0


@pytest.mark.asyncio
async def test_local_reranker_empty_chunks_and_non_positive_top_n() -> None:
    mock_model = _MockCrossEncoder(logits=[1.0])
    reranker = LocalCrossEncoderReranker(model=mock_model)

    assert await reranker.rerank("query", [], top_n=5) == []
    assert await reranker.rerank("query", [_chunk("c1", "text")], top_n=0) == []
    assert mock_model.calls == []


@pytest.mark.asyncio
async def test_local_reranker_extreme_logits_stay_in_unit_interval() -> None:
    mock_model = _MockCrossEncoder(logits=[-1000.0, 0.0, 1000.0])
    reranker = LocalCrossEncoderReranker(model=mock_model)
    chunks = [_chunk("neg", "a"), _chunk("zero", "b"), _chunk("pos", "c")]

    result = await reranker.rerank("q", chunks, top_n=3)

    assert [c.chunk_id for c in result] == ["pos", "zero", "neg"]
    assert all(0.0 <= c.score <= 1.0 for c in result)
    assert result[0].score == 1.0
    assert result[1].score == 0.5
    assert result[2].score == 0.0


@pytest.mark.asyncio
async def test_local_reranker_loads_cross_encoder_lazily_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls: list[dict[str, Any]] = []

    class _FakeCrossEncoderClass:
        def __init__(
            self,
            model_name: str,
            *,
            device: str,
            max_length: int,
            activation_fn: object,
            model_kwargs: dict[str, Any] | None = None,
        ) -> None:
            init_calls.append(
                {
                    "model_name": model_name,
                    "device": device,
                    "max_length": max_length,
                    "activation_fn": activation_fn,
                    "model_kwargs": model_kwargs,
                }
            )

        def predict(
            self,
            pairs: list[tuple[str, str]],
            *,
            batch_size: int = 16,
            show_progress_bar: bool = False,
        ) -> list[float]:
            return [0.25 for _ in pairs]

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.CrossEncoder = _FakeCrossEncoderClass  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    reranker = LocalCrossEncoderReranker(model_path="/models/bge-reranker-v2-m3")
    assert init_calls == []

    await reranker.rerank("q1", [_chunk("c1", "text 1")], top_n=1)
    await reranker.rerank("q2", [_chunk("c2", "text 2")], top_n=1)

    assert len(init_calls) == 1
    call = init_calls[0]
    assert call["model_name"] == "/models/bge-reranker-v2-m3"
    assert call["device"] == "cpu"
    assert call["max_length"] == 256
    # Regression: raw logits (Identity) so sigmoid is applied exactly once.
    assert type(call["activation_fn"]).__name__ == "Identity"


def test_rerank_config_defaults_and_backward_compat() -> None:
    default_cfg = Settings(_env_file=None, APP_ENV="dev")  # type: ignore[call-arg]
    assert default_cfg.rerank_provider == RerankProvider.BEDROCK
    assert default_cfg.effective_rerank_provider == RerankProvider.BEDROCK
    assert default_cfg.rerank_model_path == "/models/bge-reranker-v2-m3"

    legacy_fake_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        RERANK_FAKE=True,
    )
    assert legacy_fake_cfg.effective_rerank_provider == RerankProvider.FAKE


@pytest.mark.parametrize("env", ["prod", "production", "staging"])
def test_rerank_provider_fake_rejected_outside_dev(env: str) -> None:
    with pytest.raises(ValidationError, match="forbidden when APP_ENV"):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            APP_ENV=env,
            RERANK_PROVIDER="fake",
        )


def test_build_reranker_wiring_selects_expected_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Avoid real AWS client creation when testing bedrock selection.
    monkeypatch.setattr("boto3.client", lambda *args, **kwargs: object())

    bedrock_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        RERANK_PROVIDER="bedrock",
    )
    assert isinstance(build_reranker(bedrock_cfg), CohereReranker)

    local_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        RERANK_PROVIDER="local",
        RERANK_MODEL_PATH="/custom/bge-reranker-v2-m3",
    )
    local_reranker = build_reranker(local_cfg)
    assert isinstance(local_reranker, LocalCrossEncoderReranker)
    assert local_reranker.model_path == "/custom/bge-reranker-v2-m3"

    fake_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        RERANK_PROVIDER="fake",
    )
    assert isinstance(build_reranker(fake_cfg), FakeReranker)

    legacy_fake_cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        RERANK_FAKE=True,
    )
    assert isinstance(build_reranker(legacy_fake_cfg), FakeReranker)


def test_cpu_supports_bf16_detection(tmp_path: Any) -> None:
    from ai_service.infrastructure.rerank.local_cross_encoder import _cpu_supports_bf16

    missing = tmp_path / "nonexistent_cpuinfo"
    assert _cpu_supports_bf16(missing) is False

    no_bf16 = tmp_path / "cpuinfo_plain"
    no_bf16.write_text("processor\t: 0\nflags\t\t: fpu vme avx2\n", encoding="utf-8")
    assert _cpu_supports_bf16(no_bf16) is False

    avx512 = tmp_path / "cpuinfo_avx512"
    avx512.write_text("processor\t: 0\nflags\t\t: fpu avx512_bf16 avx2\n", encoding="utf-8")
    assert _cpu_supports_bf16(avx512) is True

    amx = tmp_path / "cpuinfo_amx"
    amx.write_text("processor\t: 0\nflags\t\t: fpu amx_bf16\n", encoding="utf-8")
    assert _cpu_supports_bf16(amx) is True


@pytest.mark.asyncio
async def test_local_reranker_bf16_dtype_and_tensor_score_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    init_calls: list[dict[str, Any]] = []

    class _FakeCrossEncoderClass:
        def __init__(
            self,
            model_name: str,
            *,
            device: str,
            max_length: int,
            activation_fn: object,
            model_kwargs: dict[str, Any] | None = None,
        ) -> None:
            init_calls.append(
                {
                    "model_name": model_name,
                    "max_length": max_length,
                    "model_kwargs": model_kwargs,
                }
            )

        def predict(
            self,
            pairs: list[tuple[str, str]],
            *,
            batch_size: int = 16,
            show_progress_bar: bool = False,
        ) -> Any:
            return torch.tensor([5.59 for _ in pairs], dtype=torch.bfloat16)

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.CrossEncoder = _FakeCrossEncoderClass  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    monkeypatch.setattr(
        "ai_service.infrastructure.rerank.local_cross_encoder._cpu_supports_bf16",
        lambda: True,
    )

    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        APP_ENV="dev",
        RERANK_PROVIDER="local",
        RERANK_MAX_LENGTH=128,
        RERANK_DTYPE="auto",
    )
    reranker = build_reranker(cfg)
    assert isinstance(reranker, LocalCrossEncoderReranker)
    assert reranker.max_length == 128
    assert reranker.dtype == "auto"

    result = await reranker.rerank("q", [_chunk("c1", "text")], top_n=1)
    assert len(result) == 1
    assert isinstance(result[0].score, float)
    assert 0.99 < result[0].score < 1.0
    assert init_calls[0]["max_length"] == 128
    assert init_calls[0]["model_kwargs"] == {"torch_dtype": torch.bfloat16}


def test_rerank_config_max_length_bounds_and_dtype() -> None:
    cfg = Settings(_env_file=None, APP_ENV="dev")  # type: ignore[call-arg]
    assert cfg.rerank_max_length == 256
    assert cfg.rerank_dtype == "auto"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, APP_ENV="dev", RERANK_MAX_LENGTH=32)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, APP_ENV="dev", RERANK_MAX_LENGTH=1024)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        Settings(_env_file=None, APP_ENV="dev", RERANK_DTYPE="fp16")  # type: ignore[call-arg]
