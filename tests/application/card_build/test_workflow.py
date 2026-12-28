"""Unit tests for the Corrective RAG card-build LangGraph workflow and runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from ai_service.application.card_build import (
    CardBuildConfig,
    CardBuildDeps,
    CardBuildRunner,
    build_card_graph,
    has_term_overlap,
    plan_targets,
)
from ai_service.application.card_build.nodes import (
    node_plan,
    node_retrieve,
    node_revise,
    node_verify,
)
from ai_service.cli import main as cli_main
from ai_service.domain.errors import BudgetExceededError
from ai_service.domain.models import (
    BuildJobStatus,
    Card,
    CardKind,
    Chunk,
    L3Verdict,
    TurnCost,
)
from ai_service.infrastructure.postgres.card_bank import InMemoryCardBank
from ai_service.infrastructure.postgres.job_repo import InMemoryJobRepository


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    heading_path: str = "Python > Asyncio",
    skill: str = "python",
    score: float = 0.85,
    tier: int = 1,
    split: str = "dev",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id="doc_1",
        parent_id="par_1",
        index_text=text,
        heading_path=heading_path,
        skills=(skill,),
        tier=tier,
        split=split,
        score=score,
    )


@dataclass
class FakeRetriever:
    scoped_chunks: list[Chunk]
    broader_chunks: list[Chunk] = field(default_factory=list)
    calls: list[str | None] = field(default_factory=list)

    async def search(
        self,
        query: str,
        *,
        skill_ids: list[str] | None = None,
        top_k: int = 20,
        heading_prefix: str | None = None,
    ) -> list[Chunk]:
        _ = (query, skill_ids, top_k)
        self.calls.append(heading_prefix)
        if heading_prefix is None and self.broader_chunks:
            return list(self.broader_chunks)
        return list(self.scoped_chunks)


@dataclass
class FakeEmbedder:
    vector: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])

    @property
    def model_id(self) -> str:
        return "fake-embed"

    @property
    def dimension(self) -> int:
        return len(self.vector)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [list(self.vector) for _ in texts]


@dataclass
class ScriptedLLM:
    responses: list[dict[str, Any]]
    cost_per_call: float = 0.02
    calls: int = 0
    prompts: list[str] = field(default_factory=list)

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model_id: str,
        max_tokens: int = 1024,
    ) -> tuple[dict[str, Any], TurnCost]:
        _ = (system_prompt, max_tokens)
        self.prompts.append(user_prompt)
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx], TurnCost(
            prompt_tokens=200,
            completion_tokens=150,
            estimated_cost_usd=self.cost_per_call,
            model_id=model_id,
        )


@dataclass
class ScriptedVerifier:
    verdict_by_substring: dict[str, L3Verdict] = field(default_factory=dict)
    default_verdict: L3Verdict = L3Verdict.SUPPORTED
    probe_ok_by_substring: dict[str, bool] = field(default_factory=dict)
    diagnose_ok_by_substring: dict[str, bool] = field(default_factory=dict)
    reason_by_substring: dict[str, str] = field(default_factory=dict)
    cost_per_call: float = 0.005
    calls: int = 0

    async def verify_card(
        self,
        *,
        question: str,
        nuggets: list[dict[str, Any]],
        evidence: list[str],
    ) -> tuple[list[dict[str, Any]], TurnCost]:
        _ = (question, evidence)
        self.calls += 1
        results: list[dict[str, Any]] = []
        for nugget in nuggets:
            text = str(nugget.get("text", ""))
            verdict = self.default_verdict
            for needle, mapped in self.verdict_by_substring.items():
                if needle in text:
                    verdict = mapped
                    break
            probe_ok = True
            for needle, ok in self.probe_ok_by_substring.items():
                if needle in text:
                    probe_ok = ok
                    break
            diagnose_ok = True
            for needle, ok in self.diagnose_ok_by_substring.items():
                if needle in text:
                    diagnose_ok = ok
                    break
            reason = ""
            for needle, r in self.reason_by_substring.items():
                if needle in text:
                    reason = r
                    break
            results.append(
                {
                    "verdict": verdict,
                    "probe_ok": probe_ok,
                    "diagnose_ok": diagnose_ok,
                    "reason": reason,
                    "term_overlap_ok": True,
                }
            )
        return results, TurnCost(
            prompt_tokens=100,
            completion_tokens=20,
            estimated_cost_usd=self.cost_per_call,
            model_id="openai.gpt-oss-120b-1:0",
        )


def _aux_chunk(chunk_id: str = "c_aux", skill: str = "python") -> Chunk:
    return _make_chunk(
        chunk_id,
        "Additional Python asyncio event loop reference context for multi-chunk retrieval.",
        skill=skill,
    )


def _good_draft_payload(
    chunk_id: str = "c1",
    evidence_quote: str = "Python asyncio event loop",
) -> dict[str, Any]:
    return {
        "question_text": "Explain how Python asyncio event loop schedules coroutines.",
        "difficulty": 3,
        "nuggets": [
            {
                "text": "The asyncio event loop runs single-threaded cooperative multitasking.",
                "importance": "core",
                "chunk_ids": [chunk_id],
                "evidence_quote": evidence_quote,
                "probe_question": "Why is asyncio cooperative rather than preemptive?",
                "diagnose_question": "What happens if a coroutine blocks the event loop?",
            },
            {
                "text": "Coroutines yield control back to the event loop at await expressions.",
                "importance": "core",
                "chunk_ids": [chunk_id],
                "evidence_quote": evidence_quote,
                "probe_question": "What does await do inside a coroutine?",
                "diagnose_question": "How do you diagnose missing await bugs?",
            },
            {
                "text": "Tasks wrap coroutines to schedule concurrent execution on the event loop.",
                "importance": "detail",
                "chunk_ids": [chunk_id],
                "evidence_quote": evidence_quote,
                "probe_question": "How does create_task differ from awaiting directly?",
                "diagnose_question": "What happens to an unawaited task exception?",
            },
        ],
    }


@pytest.mark.asyncio
async def test_happy_path_store_main_and_child_cards() -> None:
    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking. "
        "Coroutines yield control at await expressions. Tasks wrap coroutines.",
    )
    bank = InMemoryCardBank()
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")]),
        verifier=ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED),
        embedder=FakeEmbedder(),
        card_bank=bank,
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "stored"
    assert result["revision_count"] == 0
    stored = result["stored_cards"]
    # 1 main + 3 probe + 3 diagnose = 7 cards
    assert len(stored) == 7
    main_cards, total = await bank.list_cards(skill_id="python", kind=CardKind.MAIN)
    assert total == 1
    assert len(main_cards[0].nuggets) == 3
    assert main_cards[0].embedding is not None


@pytest.mark.asyncio
async def test_route_expand_and_revise_on_unsupported_nugget() -> None:
    c1 = _make_chunk("c1", "Python asyncio event loop runs cooperative coroutines and tasks.")
    c2 = _make_chunk(
        "c2",
        "Python asyncio event loop schedules coroutines at await expressions and wraps tasks.",
        heading_path="Python > Concurrency",
    )
    bad_draft = _good_draft_payload("c1")
    # Nugget 0 has zero term overlap with c1 -> code rule + verifier marks unsupported
    bad_draft["nuggets"][0]["text"] = "Quantum entanglement teleports qubits instantaneously."
    fixed_draft = _good_draft_payload("c2")

    retriever = FakeRetriever(scoped_chunks=[c1, _aux_chunk()], broader_chunks=[c2])
    llm = ScriptedLLM([bad_draft, fixed_draft])
    verifier = ScriptedVerifier(
        verdict_by_substring={"Quantum": L3Verdict.UNSUPPORTED},
        default_verdict=L3Verdict.SUPPORTED,
    )
    deps = CardBuildDeps(
        retriever=retriever,
        reranker=None,
        llm=llm,
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "stored"
    assert result["revision_count"] == 1
    assert llm.calls == 2
    assert None in retriever.calls  # broader retrieval without heading_prefix


def _verdict(name: str) -> Any:
    """Return L3Verdict.<NAME> if present, else a StrEnum-compatible stand-in."""
    return getattr(L3Verdict, name.upper(), SimpleNamespace(value=name.lower()))


@pytest.mark.asyncio
async def test_route_revise_from_chunks_on_contradicted_nugget() -> None:
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative coroutines at await and tasks.",
    )
    contradicted_draft = _good_draft_payload("c1")
    contradicted_draft["nuggets"][0]["text"] = (
        "The asyncio event loop uses preemptive kernel threads."
    )
    fixed_draft = _good_draft_payload("c1")

    llm = ScriptedLLM([contradicted_draft, fixed_draft])
    verifier = ScriptedVerifier(
        verdict_by_substring={"preemptive kernel": _verdict("contradicted")},
        default_verdict=L3Verdict.SUPPORTED,
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=llm,
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "stored"
    assert result["revision_count"] == 1
    assert result["route_decision"] == "store"
    assert llm.calls == 2


@pytest.mark.asyncio
async def test_route_drop_when_insufficient_leaves_fewer_than_three_nuggets() -> None:
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative coroutines at await and tasks.",
    )
    verifier = ScriptedVerifier(
        verdict_by_substring={"Tasks wrap": _verdict("insufficient")},
        default_verdict=L3Verdict.SUPPORTED,
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")]),
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "dropped"
    assert result["revision_count"] == 0


@pytest.mark.asyncio
async def test_a1_unsupported_with_term_overlap_stays_unsupported_not_contradicted() -> None:
    """A1 regression: UNSUPPORTED with term overlap must stay 'unsupported', not 'contradicted'."""
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative coroutines at await and tasks.",
    )
    draft = _good_draft_payload("c1")
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=ScriptedLLM([draft]),
        verifier=ScriptedVerifier(
            verdict_by_substring={"cooperative multitasking": L3Verdict.UNSUPPORTED},
            default_verdict=L3Verdict.SUPPORTED,
        ),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    verified = await node_verify(
        {"chunks": [c1], "draft_nuggets": draft["nuggets"], "cost_usd": 0.0},
        deps,
    )
    first = verified["verified_nuggets"][0]
    assert first["term_overlap_ok"] is True
    assert first["verdict"] == "unsupported"


@pytest.mark.asyncio
async def test_revision_loop_capped_at_one() -> None:
    c1 = _make_chunk("c1", "Python asyncio event loop runs cooperative coroutines and tasks.")
    always_bad = _good_draft_payload("c1")
    always_bad["nuggets"][0]["text"] = "Unrelated astronomy nebula statement."
    llm = ScriptedLLM([always_bad, always_bad, always_bad])
    verifier = ScriptedVerifier(
        verdict_by_substring={"astronomy": L3Verdict.UNSUPPORTED},
        default_verdict=L3Verdict.SUPPORTED,
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=llm,
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "dropped"
    assert result["revision_count"] == 1
    assert llm.calls == 2  # initial draft + exactly 1 revision


@pytest.mark.asyncio
async def test_dedup_cross_skill_appends_skill_id() -> None:
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative coroutines at await and tasks.",
        skill="backend",
    )
    bank = InMemoryCardBank()
    existing = Card(
        card_id="card_existing",
        skill_ids=("python",),
        kind=CardKind.MAIN,
        question_text="Explain asyncio event loop.",
        difficulty=3,
        embedding=(1.0, 0.0, 0.0, 0.0),
    )
    await bank.save_card(existing)

    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")]),
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(vector=[1.0, 0.0, 0.0, 0.0]),
        card_bank=bank,
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "backend", "heading_path": "Python > Asyncio"})

    assert result["status"] == "merged"
    assert result["merged_card_id"] == "card_existing"
    updated = await bank.get_card("card_existing")
    assert updated is not None
    assert set(updated.skill_ids) == {"python", "backend"}


@pytest.mark.asyncio
async def test_runner_resume_no_duplicates_and_budget_ceiling() -> None:
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative coroutines at await and tasks.",
    )
    bank = InMemoryCardBank()
    job_repo = InMemoryJobRepository()

    # Each item costs 0.02 (L2) + 1 * 0.005 (batched L3) = 0.025 USD
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")], cost_per_call=0.02),
        verifier=ScriptedVerifier(cost_per_call=0.005),
        embedder=FakeEmbedder(vector=[0.0, 0.0, 0.0, 0.0]),  # zero vector -> no dedup merge
        card_bank=bank,
        config=CardBuildConfig(max_budget_usd=0.02),
    )
    runner = CardBuildRunner(deps, job_repo)
    targets = [
        ("python", "Python > Asyncio"),
        ("python", "Python > Generators"),
    ]

    # First run hits budget ceiling after 1st target (0.025 >= 0.02) -> FAILED with reason
    report1 = await runner.run(targets=targets, job_id="job_resume_1", max_budget_usd=0.02)
    assert report1.budget_exceeded is True
    assert report1.cards_created == 1
    assert report1.processed_targets == 1
    assert report1.status == BuildJobStatus.FAILED
    job1 = await job_repo.get_job("job_resume_1")
    assert job1 is not None
    assert job1.status == BuildJobStatus.FAILED
    assert "Budget exceeded" in job1.error_message

    # Resume with higher budget: skips 1st target, processes 2nd target, no duplicates
    report2 = await runner.run(targets=targets, job_id="job_resume_1", max_budget_usd=1.0)
    assert report2.budget_exceeded is False
    assert report2.skipped_resumed == 1
    assert report2.cards_created == 2
    _, total_main = await bank.list_cards(skill_id="python", kind=CardKind.MAIN)
    assert total_main == 2


def test_plan_targets_and_term_overlap_and_cli_dry_run(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_ENV", "dev")
    chunks = {
        "python": [
            _make_chunk("c1", "text", heading_path="A", tier=2, split="train"),
            _make_chunk("c2", "text", heading_path="B", tier=2, split="eval"),  # wrong split
            _make_chunk("c3", "text", heading_path="C", tier=1, split="train"),  # wrong tier
            _make_chunk("c4", "text", heading_path="D", tier=2, split="train"),
        ]
    }
    targets = plan_targets(
        skill_chunks=chunks,
        existing_counts={"python": 4},
        cards_per_skill=5,
        target_tier=2,
        target_split="train",
    )
    assert targets == [("python", "A")]
    assert has_term_overlap("asyncio event loop", ["Python asyncio schedules tasks"]) is True
    assert has_term_overlap("quantum qubits", ["Python asyncio schedules tasks"]) is False

    exit_code = cli_main(["build-cards", "--skills", "python,sql", "--dry-run"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert '"dry_run": true' in out
    assert '"python"' in out


@pytest.mark.asyncio
async def test_c1_node_plan_uses_plan_targets_for_tier_b_and_split() -> None:
    """C1 regression: node_plan uses plan_targets to select Tier B headings respecting split."""
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")]),
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    chunks = {
        "python": [
            _make_chunk("c1", "eval chunk", heading_path="EvalOnly", tier=2, split="eval"),
            _make_chunk("c2", "tier1 chunk", heading_path="Tier1Only", tier=1, split="train"),
            _make_chunk(
                "c3", "tier2 train 1", heading_path="Python > Asyncio", tier=2, split="train"
            ),
            _make_chunk(
                "c4", "tier2 train 2", heading_path="Python > Typing", tier=2, split="train"
            ),
        ]
    }
    planned_state = await node_plan(
        {
            "skill_id": "python",
            "skill_chunks": chunks,
            "existing_counts": {"python": 3},
            "target_main_cards_per_skill": 5,
            "tier": 2,
            "split": "train",
        },
        deps,
    )
    assert planned_state["planned_targets"] == [
        ("python", "Python > Asyncio"),
        ("python", "Python > Typing"),
    ]
    assert planned_state["heading_path"] == "Python > Asyncio"
    assert planned_state["skip_reason"] is None


def test_c1_cli_build_cards_blocks_without_confirm_cost_and_runs_with_flag(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """C1 regression: build-cards blocks live mode without --confirm-cost and runs if confirmed."""
    with patch("ai_service.cli.Settings") as mock_settings_cls:
        cfg = SimpleNamespace(
            llm_fake=False,
            verifier_fake=False,
            rerank_fake=False,
            l2_model_id="claude-sonnet",
            l3_model_id="openai.gpt-oss-120b-1:0",
            effective_rerank_provider="bedrock",
        )
        mock_settings_cls.return_value = cfg
        code_blocked = cli_main(["build-cards", "--skills", "python"])
        assert code_blocked == 1
        blocked_out = capsys.readouterr().out
        assert '"blocked_confirm_cost"' in blocked_out

        fake_report = {
            "job_id": "job_live_1",
            "status": "completed",
            "cards_created": 2,
            "total_cost_usd": 0.12,
        }
        with patch(
            "ai_service.cli._run_build_cards_live",
            new=AsyncMock(return_value=fake_report),
        ) as mock_run:
            code_ok = cli_main(
                [
                    "build-cards",
                    "--skills",
                    "python",
                    "--confirm-cost",
                    "--output-dir",
                    str(tmp_path),
                ]
            )
            assert code_ok == 0
            mock_run.assert_awaited_once()
            ok_out = capsys.readouterr().out
            assert '"job_live_1"' in ok_out


@pytest.mark.asyncio
async def test_c2_node_revise_replaces_weakest_existing_chunks_with_reranked() -> None:
    """C2 regression: expand_and_revise replaces weakest existing chunks instead of truncating."""
    existing = [
        _make_chunk(f"old_{i}", f"existing asyncio text {i}", score=0.90 - i * 0.1)
        for i in range(5)
    ]
    broader_new = [
        _make_chunk("new_high", "new broader asyncio evidence high", score=0.88),
        _make_chunk("new_mid", "new broader asyncio evidence mid", score=0.72),
    ]

    class _IdentityReranker:
        async def rerank(
            self,
            query: str,
            chunks: list[Chunk],
            *,
            top_n: int = 5,
        ) -> list[Chunk]:
            _ = query
            return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_n]

    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=existing, broader_chunks=broader_new),
        reranker=_IdentityReranker(),
        llm=ScriptedLLM([_good_draft_payload("new_high")]),
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
        config=CardBuildConfig(max_chunks_for_draft=5),
    )
    verified = [
        {
            "text": "Unsupported claim",
            "importance": "core",
            "chunk_ids": ["old_0"],
            "probe_question": "",
            "diagnose_question": "",
            "verdict": "unsupported",
            "term_overlap_ok": False,
            "probe_verified": False,
            "diagnose_verified": False,
        }
    ]
    res = await node_revise(
        {
            "skill_id": "python",
            "heading_path": "Python > Asyncio",
            "chunks": existing,
            "verified_nuggets": verified,
            "revision_count": 0,
            "cost_usd": 0.0,
        },
        deps,
    )
    chunk_ids = [c.chunk_id for c in res["chunks"]]
    assert len(chunk_ids) == 5
    assert "new_high" in chunk_ids
    assert "new_mid" in chunk_ids
    # Weakest existing chunks (old_4: 0.50, old_3: 0.60) were replaced
    assert "old_4" not in chunk_ids
    assert "old_3" not in chunk_ids


@pytest.mark.asyncio
async def test_c3_runner_marks_job_failed_on_budget_exceeded_error() -> None:
    """C3 regression: BudgetExceededError during card build marks job FAILED with reason."""
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative coroutines at await and tasks.",
    )

    class _BudgetRaisingLLM:
        async def generate_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            model_id: str,
            max_tokens: int = 1024,
        ) -> tuple[dict[str, Any], TurnCost]:
            _ = (system_prompt, user_prompt, model_id, max_tokens)
            raise BudgetExceededError("Daily LLM budget $1.00 exceeded")

    job_repo = InMemoryJobRepository()
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, _aux_chunk(skill=c1.skills[0])]),
        reranker=None,
        llm=_BudgetRaisingLLM(),
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    runner = CardBuildRunner(deps, job_repo)
    report = await runner.run(
        targets=[("python", "Python > Asyncio")],
        job_id="job_budget_err",
    )
    assert report.budget_exceeded is True
    assert report.status == BuildJobStatus.FAILED
    job = await job_repo.get_job("job_budget_err")
    assert job is not None
    assert job.status == BuildJobStatus.FAILED
    assert "Daily LLM budget" in job.error_message



@pytest.mark.asyncio
async def test_graph_verifier_calls_at_most_two_per_card_and_bad_probe_keeps_nugget() -> None:
    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking. "
        "Coroutines yield control at await expressions. Tasks wrap coroutines.",
    )
    bank = InMemoryCardBank()
    verifier = ScriptedVerifier(
        default_verdict=L3Verdict.SUPPORTED,
        probe_ok_by_substring={"cooperative": False},
        reason_by_substring={"cooperative": "probe asks about threads not in chunk"},
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")]),
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=bank,
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "stored"
    assert verifier.calls == 1
    assert verifier.calls <= 2
    main_cards = [c for c in result["stored_cards"] if c.kind == CardKind.MAIN]
    probe_cards = [c for c in result["stored_cards"] if c.kind == CardKind.PROBE]
    assert len(main_cards) == 1
    assert len(main_cards[0].nuggets) == 3
    # Bad probe was omitted without downgrading the nugget
    assert len(probe_cards) == 2


@pytest.mark.asyncio
async def test_graph_no_keyword_overlap_stays_supported() -> None:
    chunk = _make_chunk(
        "c1",
        "Keeping frequently accessed entries in memory accelerates lookups.",
    )
    draft = {
        "question_text": "Explain caching.",
        "difficulty": 2,
        "nuggets": [
            {
                "text": "Storing hot items in RAM lowers latency.",
                "importance": "core",
                "chunk_ids": ["c1"],
                "evidence_quote": (
                    "Keeping frequently accessed entries in memory accelerates lookups."
                ),
                "probe_question": "Why store hot items in RAM?",
                "diagnose_question": "What happens on eviction?",
            },
            {
                "text": "Fast storage avoids slow disk reads.",
                "importance": "core",
                "chunk_ids": ["c1"],
                "evidence_quote": (
                    "Keeping frequently accessed entries in memory accelerates lookups."
                ),
                "probe_question": "Why avoid disk reads?",
                "diagnose_question": "How do you spot misses?",
            },
            {
                "text": "Popular records stay close to CPU.",
                "importance": "detail",
                "chunk_ids": ["c1"],
                "evidence_quote": (
                    "Keeping frequently accessed entries in memory accelerates lookups."
                ),
                "probe_question": "Which records stay hot?",
                "diagnose_question": "What if working set grows?",
            },
        ],
    }
    verifier = ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED)
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([draft]),
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "redis", "heading_path": "Redis > Caching"})

    assert result["status"] == "stored"
    assert verifier.calls == 1
    assert all(n["verdict"] == "supported" for n in result["verified_nuggets"])
    assert any(n["term_overlap_ok"] is False for n in result["verified_nuggets"])


@pytest.mark.asyncio
async def test_graph_fewer_than_three_drops_with_reason_and_calls_le_2() -> None:
    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking. "
        "Coroutines yield control at await expressions. Tasks wrap coroutines.",
    )
    verifier = ScriptedVerifier(
        default_verdict=L3Verdict.SUPPORTED,
        verdict_by_substring={"Tasks wrap": L3Verdict.CONTRADICTED},
        reason_by_substring={"Tasks wrap": "contradicts chunk"},
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1"), _good_draft_payload("c1")]),
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "dropped"
    assert result["drop_reason"]
    assert "supported=2" in result["drop_reason"]
    assert verifier.calls == 2


@pytest.mark.asyncio
async def test_runner_records_metadata_and_appends_predictions_per_item(tmp_path: Path) -> None:
    import json

    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking. "
        "Coroutines yield control at await expressions. Tasks wrap coroutines.",
    )
    job_repo = InMemoryJobRepository()
    preds_path = tmp_path / "predictions.jsonl"
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([_good_draft_payload("c1")]),
        verifier=ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    runner = CardBuildRunner(deps, job_repo)
    report = await runner.run(
        targets=[("python", "Python > Asyncio")],
        job_id="job_preds",
        predictions_path=preds_path,
    )
    assert report.cards_created == 1
    items = await job_repo.list_items("job_preds")
    assert len(items) == 1
    assert "drop_reason" in items[0].metadata
    verdicts = json.loads(items[0].metadata["nugget_verdicts"])
    assert len(verdicts) == 3
    assert all(v["verdict"] == "supported" for v in verdicts)

    lines = preds_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["outcome"] == "stored"
    assert len(rec["nugget_verdicts"]) == 3


@pytest.mark.asyncio
async def test_retrieve_skips_when_fewer_than_two_chunks() -> None:
    single_chunk = _make_chunk("c1", "Only one chunk available for this heading.")
    llm = ScriptedLLM([_good_draft_payload("c1")])
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[single_chunk]),
        reranker=None,
        llm=llm,
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "skipped"
    assert result["skip_reason"] == "too_few_chunks"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_evidence_quote_fuzzy_markdown_and_unmatched_keeps_nugget() -> None:
    c1 = _make_chunk(
        "c1",
        "| Setting | Value |\n"
        "| --- | --- |\n"
        "| Default Value | Specified in the configuration. |\n"
        "Use **`blocksize`** (Type: `long`) for HDFS blocks.",
    )
    c2 = _make_chunk("c2", "WAL records changes before data pages are flushed to disk.")
    draft = {
        "question_text": "Explain configuration and WAL.",
        "difficulty": 3,
        "nuggets": [
            {
                "text": "Default value comes from configuration.",
                "importance": "core",
                "chunk_ids": ["c1"],
                # Markdown table row quote without pipes
                "evidence_quote": "Default Value: Specified in the configuration.",
                "probe_question": "Why?",
                "diagnose_question": "How?",
            },
            {
                "text": "blocksize is a long type.",
                "importance": "core",
                "chunk_ids": ["c1"],
                # Bold/backtick/parens stripped
                "evidence_quote": "Use blocksize Type: long for HDFS blocks.",
                "probe_question": "Why?",
                "diagnose_question": "How?",
            },
            {
                "text": "WAL writes ahead of data pages.",
                "importance": "core",
                # Cited c1, but quote is actually in c2 -> must match c2 and add c2 to chunk_ids
                "chunk_ids": ["c1"],
                "evidence_quote": "WAL records changes before data pages are flushed to disk.",
                "probe_question": "Why?",
                "diagnose_question": "How?",
            },
            {
                "text": "Unmatched quote nugget stays for verifier with empty quote.",
                "importance": "detail",
                "chunk_ids": ["c1"],
                "evidence_quote": "This sentence does not exist anywhere.",
                "probe_question": "Why?",
                "diagnose_question": "How?",
            },
            {
                "text": "No valid chunk_ids nugget is dropped.",
                "importance": "detail",
                "chunk_ids": ["c_invalid"],
                "evidence_quote": "Nonexistent quote.",
                "probe_question": "Why?",
                "diagnose_question": "How?",
            },
        ],
    }
    verifier = ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED)
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, c2]),
        reranker=None,
        llm=ScriptedLLM([draft]),
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "postgres", "heading_path": "Postgres > MVCC"})

    assert result["status"] == "stored"
    # 4 nuggets survive (the 5th had no valid chunk_ids and no quote match)
    assert len(result["draft_nuggets"]) == 4
    assert result["draft_nuggets"][0]["evidence_quote"] == (
        "Default Value: Specified in the configuration."
    )
    assert result["draft_nuggets"][1]["evidence_quote"] == (
        "Use blocksize Type: long for HDFS blocks."
    )
    assert "c2" in result["draft_nuggets"][2]["chunk_ids"]
    assert result["draft_nuggets"][3]["evidence_quote"] == ""


@pytest.mark.asyncio
async def test_revise_keeps_supported_nuggets_and_requests_only_replacements() -> None:
    c1 = _make_chunk("c1", "Chunk one explains event loop cooperative scheduling.")
    c2 = _make_chunk("c2", "Chunk two explains coroutine await suspension points.")
    c3 = _make_chunk("c3", "Chunk three explains task cancellation and timeouts.")

    initial_draft = {
        "question_text": "Original question that must be preserved.",
        "difficulty": 3,
        "nuggets": [
            {
                "text": "Event loop uses cooperative scheduling.",
                "importance": "core",
                "chunk_ids": ["c1"],
                "evidence_quote": "Chunk one explains event loop cooperative scheduling.",
                "probe_question": "P1",
                "diagnose_question": "D1",
            },
            {
                "text": "Coroutines suspend at await points.",
                "importance": "core",
                "chunk_ids": ["c2"],
                "evidence_quote": "Chunk two explains coroutine await suspension points.",
                "probe_question": "P2",
                "diagnose_question": "D2",
            },
            {
                "text": "BAD_NUGGET from c1 that fails verification.",
                "importance": "detail",
                "chunk_ids": ["c1"],
                "evidence_quote": "Chunk one explains event loop cooperative scheduling.",
                "probe_question": "P3",
                "diagnose_question": "D3",
            },
        ],
    }
    replacement_draft = {
        "question_text": "Rewritten question that should NOT overwrite original.",
        "difficulty": 4,
        "nuggets": [
            {
                "text": "Tasks support cancellation and timeouts.",
                "importance": "core",
                "chunk_ids": ["c3"],
                "evidence_quote": "Chunk three explains task cancellation and timeouts.",
                "probe_question": "P4",
                "diagnose_question": "D4",
            },
        ],
    }
    llm = ScriptedLLM([initial_draft, replacement_draft])
    verifier = ScriptedVerifier(
        verdict_by_substring={"BAD_NUGGET": L3Verdict.CONTRADICTED},
        default_verdict=L3Verdict.SUPPORTED,
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[c1, c2, c3]),
        reranker=None,
        llm=llm,
        verifier=verifier,
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})

    assert result["status"] == "stored"
    assert result["revision_count"] == 1
    assert result["draft_question"] == "Original question that must be preserved."
    nugget_texts = [n["text"] for n in result["draft_nuggets"]]
    assert "Event loop uses cooperative scheduling." in nugget_texts
    assert "Coroutines suspend at await points." in nugget_texts
    assert "Tasks support cancellation and timeouts." in nugget_texts
    assert "BAD_NUGGET from c1 that fails verification." not in nugget_texts
    # One nugget failed and two were kept, so exactly one replacement is needed
    # and preferred chunks not cited by failed nugget (c2, c3)
    assert "at least 1 and at most 1 replacement rubric nuggets" in llm.prompts[1]
    assert "c2, c3" in llm.prompts[1]


def test_draft_prompt_requests_only_needed_nuggets_and_evidence_quote() -> None:
    from ai_service.application.card_build.prompts import (
        L2_DRAFT_SYSTEM_PROMPT,
        build_draft_user_prompt,
    )

    assert "exactly 5" not in L2_DRAFT_SYSTEM_PROMPT
    assert "list of 3 to 5 objects" in L2_DRAFT_SYSTEM_PROMPT
    assert "Never add a nugget to reach a number" in L2_DRAFT_SYSTEM_PROMPT
    assert "evidence_quote" in L2_DRAFT_SYSTEM_PROMPT
    prompt = build_draft_user_prompt(
        skill_id="python",
        heading_path="Python > Asyncio",
        chunks=[_make_chunk("c1", "text 1"), _make_chunk("c2", "text 2")],
    )
    assert "3 to 5 rubric nuggets, only those the question needs" in prompt
    assert "evidence_quote" in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kept", "failed", "expected"),
    [
        (3, 1, "at least 0 and at most 1 replacement"),
        (4, 1, "at least 0 and at most 1 replacement"),
        (1, 3, "at least 2 and at most 3 replacement"),
        (0, 5, "at least 3 and at most 5 replacement"),
    ],
)
async def test_revise_replaces_failed_nuggets_without_padding(
    kept: int, failed: int, expected: str
) -> None:
    result, llm = await _revise(kept=kept, failed=failed)
    assert expected in llm.prompts[0]
    assert len(result["draft_nuggets"]) == kept


@pytest.mark.asyncio
async def test_revise_flagged_question_keeps_all_nuggets_without_adding_any() -> None:
    result, llm = await _revise(kept=3, failed=0, flagged=True)
    assert "empty nuggets list" in llm.prompts[0]
    assert "replacement rubric nuggets" not in llm.prompts[0]
    assert result["draft_question"] == "How does the event loop schedule tasks?"
    assert len(result["draft_nuggets"]) == 3


async def _revise(*, kept: int, failed: int, flagged: bool = False) -> tuple[Any, ScriptedLLM]:
    chunk = _make_chunk("c1", "The event loop schedules tasks cooperatively.")
    llm = ScriptedLLM(
        [
            {
                "question_text": "How does the event loop schedule tasks?",
                "difficulty": 3,
                "nuggets": [],
            }
        ]
    )
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk]),
        reranker=None,
        llm=llm,
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    verdicts = ["supported"] * kept + ["contradicted"] * failed
    state: Any = {
        "skill_id": "python",
        "heading_path": "Python > Asyncio",
        "chunks": [chunk],
        "draft_question": "What is the event loop?",
        "verified_nuggets": [
            {
                "text": f"Point {i}",
                "importance": "core",
                "chunk_ids": ["c1"],
                "evidence_quote": "",
                "probe_question": "",
                "diagnose_question": "",
                "verdict": verdict,
                "reason": "",
            }
            for i, verdict in enumerate(verdicts)
        ],
        "raw_metadata": {"question_flagged": flagged},
    }
    return await node_revise(state, deps), llm


@pytest.mark.asyncio
async def test_retrieve_relaxes_parent_heading_up_to_two_levels_and_succeeds() -> None:
    leaf = "hadoop > WebHDFS REST API > File and Directory Operations > Delete a File/Directory"
    parent_1 = "hadoop > WebHDFS REST API > File and Directory Operations"
    parent_2 = "hadoop > WebHDFS REST API"

    c1 = _make_chunk(
        "c1",
        "WebHDFS delete endpoint removes files.",
        skill="hadoop",
        heading_path=leaf,
    )
    c2 = _make_chunk(
        "c2",
        "WebHDFS REST API supports HTTP operations on HDFS.",
        skill="hadoop",
        heading_path=parent_2,
    )

    class _PrefixRetriever:
        def __init__(self) -> None:
            self.seen_prefixes: list[str | None] = []

        async def search(
            self,
            query: str,
            *,
            skill_ids: list[str] | None = None,
            top_k: int = 20,
            heading_prefix: str | None = None,
        ) -> list[Chunk]:
            _ = (query, skill_ids, top_k)
            self.seen_prefixes.append(heading_prefix)
            if heading_prefix == parent_2:
                return [c1, c2]
            return [c1]

    retriever = _PrefixRetriever()
    deps = CardBuildDeps(
        retriever=retriever,
        reranker=None,
        llm=ScriptedLLM([]),
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    out = await node_retrieve({"skill_id": "hadoop", "heading_path": leaf}, deps)

    assert out["skip_reason"] is None
    assert len(out["chunks"]) == 2
    assert out["retrieval_heading"] == parent_2
    assert retriever.seen_prefixes == [leaf, parent_1, parent_2]


@pytest.mark.asyncio
async def test_retrieve_relax_fails_and_never_drops_below_two_segments() -> None:
    leaf = "hadoop > WebHDFS REST API > File and Directory Operations > Delete a File/Directory"
    parent_1 = "hadoop > WebHDFS REST API > File and Directory Operations"
    parent_2 = "hadoop > WebHDFS REST API"
    only_one = _make_chunk("c1", "Single chunk.", skill="hadoop", heading_path=leaf)

    class _SingleChunkRetriever:
        def __init__(self) -> None:
            self.seen_prefixes: list[str | None] = []

        async def search(
            self,
            query: str,
            *,
            skill_ids: list[str] | None = None,
            top_k: int = 20,
            heading_prefix: str | None = None,
        ) -> list[Chunk]:
            _ = (query, skill_ids, top_k)
            self.seen_prefixes.append(heading_prefix)
            return [only_one]

    retriever = _SingleChunkRetriever()
    deps = CardBuildDeps(
        retriever=retriever,
        reranker=None,
        llm=ScriptedLLM([]),
        verifier=ScriptedVerifier(),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    out = await node_retrieve({"skill_id": "hadoop", "heading_path": leaf}, deps)

    assert out["status"] == "skipped"
    assert out["skip_reason"] == "too_few_chunks"
    assert out["retrieval_heading"] == parent_2
    assert retriever.seen_prefixes == [leaf, parent_1, parent_2]
    assert "hadoop" not in retriever.seen_prefixes


def test_plan_targets_dedupes_by_first_three_segments_before_fallback() -> None:
    chunks = [
        _make_chunk("c1", "t1", skill="hadoop", heading_path="hadoop > WebHDFS > Ops > Create"),
        _make_chunk("c2", "t2", skill="hadoop", heading_path="hadoop > WebHDFS > Ops > Delete"),
        _make_chunk("c3", "t3", skill="hadoop", heading_path="hadoop > WebHDFS > Auth > Kerberos"),
        _make_chunk("c4", "t4", skill="hadoop", heading_path="hadoop > HDFS > Architecture"),
    ]
    targets_3 = plan_targets(
        skill_chunks={"hadoop": chunks},
        existing_counts={},
        cards_per_skill=3,
    )
    assert [h for _, h in targets_3] == [
        "hadoop > WebHDFS > Ops > Create",
        "hadoop > WebHDFS > Auth > Kerberos",
        "hadoop > HDFS > Architecture",
    ]

    targets_4 = plan_targets(
        skill_chunks={"hadoop": chunks},
        existing_counts={},
        cards_per_skill=4,
    )
    assert [h for _, h in targets_4] == [
        "hadoop > WebHDFS > Ops > Create",
        "hadoop > WebHDFS > Auth > Kerberos",
        "hadoop > HDFS > Architecture",
        "hadoop > WebHDFS > Ops > Delete",
    ]


@pytest.mark.asyncio
async def test_runner_concurrency_4_matches_sequential_metrics(tmp_path: Path) -> None:
    c1 = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking. "
        "Coroutines yield control at await expressions. Tasks wrap coroutines.",
    )
    c2 = _aux_chunk("c2")
    targets = [
        ("python", f"Python > Topic {i}")
        for i in range(6)
    ]

    async def _run_with(concurrency: int, job_id: str) -> tuple[Any, list[Any]]:
        job_repo = InMemoryJobRepository()
        bank = InMemoryCardBank()
        deps = CardBuildDeps(
            retriever=FakeRetriever(scoped_chunks=[c1, c2]),
            reranker=None,
            llm=ScriptedLLM([_good_draft_payload("c1")], cost_per_call=0.02),
            verifier=ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED, cost_per_call=0.005),
            embedder=FakeEmbedder(vector=[0.0, 0.0, 0.0, 0.0]),
            card_bank=bank,
            config=CardBuildConfig(cards_per_skill=10, max_budget_usd=5.0),
        )
        runner = CardBuildRunner(deps, job_repo)
        report = await runner.run(
            targets=targets,
            job_id=job_id,
            predictions_path=tmp_path / f"{job_id}.jsonl",
            concurrency=concurrency,
        )
        items = await job_repo.list_items(job_id)
        return report, items

    seq_report, seq_items = await _run_with(1, "job_seq")
    par_report, par_items = await _run_with(4, "job_par")

    assert par_report.total_targets == seq_report.total_targets == 6
    assert par_report.processed_targets == seq_report.processed_targets == 6
    assert par_report.cards_created == seq_report.cards_created == 6
    assert par_report.cards_verified == seq_report.cards_verified == 6
    assert par_report.total_nuggets == seq_report.total_nuggets
    assert par_report.total_cost_usd == pytest.approx(seq_report.total_cost_usd)
    assert par_report.failed_items == seq_report.failed_items == 0
    assert {i.target_key for i in par_items} == {i.target_key for i in seq_items}
    assert len(par_items) == 6


@pytest.mark.parametrize(
    "placeholder",
    [
        "",
        "   ",
        "N/A - Interview rubrics do not contain the actual interview question.",
        "N/A",
        "Not available: no question in source chunks.",
        "None",
        "None - unable to draft question.",
        "Unknown",
    ],
)
@pytest.mark.asyncio
async def test_a6_placeholder_question_dropped_in_draft(placeholder: str) -> None:
    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking.",
    )
    bad_payload = _good_draft_payload("c1")
    bad_payload["question_text"] = placeholder
    bank = InMemoryCardBank()
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([bad_payload]),
        verifier=ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED),
        embedder=FakeEmbedder(),
        card_bank=bank,
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})
    assert result["status"] == "dropped"
    cards, total = await bank.list_cards()
    assert total == 0
    assert cards == []


@pytest.mark.asyncio
async def test_a6_placeholder_question_rejected_in_revise_path() -> None:
    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking.",
    )
    revise_payload = _good_draft_payload("c1")
    revise_payload["question_text"] = "N/A - rubric only"
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([revise_payload]),
        verifier=ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED),
        embedder=FakeEmbedder(),
        card_bank=InMemoryCardBank(),
    )
    revised = await node_revise(
        {
            "skill_id": "python",
            "heading_path": "Python > Asyncio",
            "chunks": [chunk, _aux_chunk()],
            "draft_question": "N/A - missing",
            "draft_difficulty": 3,
            "verified_nuggets": [
                {
                    "text": "Bad nugget",
                    "importance": "core",
                    "chunk_ids": ["c1"],
                    "probe_question": "",
                    "diagnose_question": "",
                    "evidence_quote": "",
                    "verdict": "contradicted",
                    "term_overlap_ok": True,
                    "probe_verified": True,
                    "diagnose_verified": True,
                    "reason": "contradicted",
                }
            ],
            "revision_count": 0,
            "raw_metadata": {"question_flagged": True},
        },
        deps,
    )
    assert revised["draft_question"] == ""


@pytest.mark.parametrize(
    "valid_question",
    [
        "None vs undefined: how do Python and JavaScript represent missing values?",
        "What does N/A mean in R?",
        "Unknown host error in DNS: how do you troubleshoot it?",
    ],
)
@pytest.mark.asyncio
async def test_a6_real_questions_starting_with_similar_words_are_kept(
    valid_question: str,
) -> None:
    chunk = _make_chunk(
        "c1",
        "Python asyncio event loop runs single-threaded cooperative multitasking.",
    )
    payload = _good_draft_payload("c1")
    payload["question_text"] = valid_question
    bank = InMemoryCardBank()
    deps = CardBuildDeps(
        retriever=FakeRetriever(scoped_chunks=[chunk, _aux_chunk()]),
        reranker=None,
        llm=ScriptedLLM([payload]),
        verifier=ScriptedVerifier(default_verdict=L3Verdict.SUPPORTED),
        embedder=FakeEmbedder(),
        card_bank=bank,
    )
    graph = build_card_graph(deps)
    result = await graph.ainvoke({"skill_id": "python", "heading_path": "Python > Asyncio"})
    assert result["status"] == "stored"
    assert result["draft_question"] == valid_question
