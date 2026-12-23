"""Report citations must carry the source text, not only chunk IDs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ai_service.application.session.service import SessionApplicationService
from ai_service.domain.models import NuggetImportance
from ai_service.domain.policy import (
    BetaParams,
    CandidateProfile,
    NuggetEvidence,
    NuggetLabel,
    SessionState,
    SkillState,
)
from ai_service.infrastructure.fakes.models import (
    FakeEmbedder,
    FakeGuardClient,
    FakeLLMClient,
    FakeReranker,
    FakeRetriever,
)
from ai_service.infrastructure.postgres.card_bank import InMemoryCardBank
from ai_service.infrastructure.postgres.kb_repo import PostgresKbRepository

_ROW = ("c1", "pg", None, "reltuples text", "pg > EXPLAIN", ["postgresql"], 1, "train", "PG", "")


class _Pool:
    """Pool stub: returns the stored rows whose ID was requested."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_Pool]:
        yield self

    @asynccontextmanager
    async def cursor(self) -> AsyncIterator[_Pool]:
        yield self

    async def execute(self, _sql: str, params: tuple[list[str]]) -> None:
        self.calls.append(params[0])

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return [_ROW] if "c1" in self.calls[-1] else []


async def test_get_chunks_by_ids_skips_unknown_and_empty() -> None:
    pool = _Pool()
    repo = PostgresKbRepository(pool)  # type: ignore[arg-type]
    assert await repo.get_chunks_by_ids([]) == {}
    assert pool.calls == []
    found = await repo.get_chunks_by_ids(["c1", "nope"])
    assert list(found) == ["c1"]
    assert found["c1"].index_text == "reltuples text"


async def test_build_report_fills_citations_from_report_resolver() -> None:
    missing = NuggetEvidence(
        skill_id="postgresql",
        nugget_id="n1",
        nugget_text="Estimates come from reltuples",
        importance=NuggetImportance.CORE,
        label=NuggetLabel.MISSING,
        quote="",
        card_id="card1",
        chunk_ids=("c1",),
    )
    state = SessionState(
        schema_version=1,
        session_id="s1",
        profile=CandidateProfile(cv_id="cv1", jd_id="jd1"),
        skill_queue=("postgresql",),
        skill_states={
            "postgresql": SkillState(
                skill_id="postgresql",
                beta=BetaParams(alpha=1.0, beta=2.0),
                turns_asked=1,
                evidences=(missing,),
            )
        },
    )
    service = SessionApplicationService(
        card_picker=InMemoryCardBank([]),
        embedder=FakeEmbedder(),
        retriever=FakeRetriever([]),
        reranker=FakeReranker(),
        llm_client=FakeLLMClient(),
        guard_client=FakeGuardClient(),
        report_chunk_resolver=PostgresKbRepository(_Pool()).get_chunks_by_ids,  # type: ignore[arg-type]
    )
    result = await service.build_report(state)
    assert result.report.skill_reports[0].study_chunk_ids == ("c1",)
    assert result.chunk_lookup["c1"].heading_path == "pg > EXPLAIN"
