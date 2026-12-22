"""Tests for plan_targets exclusions and build-cards --until-complete pass loop."""

from __future__ import annotations

from pathlib import Path

from ai_service import cli
from ai_service.application.card_build.nodes import plan_targets
from ai_service.application.card_build.runner import CardBuildReport, make_target_key
from ai_service.domain.models import (
    BuildJobItem,
    BuildJobStatus,
    Card,
    CardKind,
    Chunk,
)
from ai_service.infrastructure.fakes.repositories import FakeCardBank, FakeJobRepository


def _chunk(skill: str, heading: str, idx: int) -> Chunk:
    return Chunk(
        chunk_id=f"{skill}_c{idx}",
        document_id=f"{skill}_doc",
        parent_id=f"{skill}_p{idx}",
        index_text=f"Content for {heading}",
        heading_path=heading,
        skills=(skill,),
        tier=1,
        split="all",
    )


def test_plan_targets_excludes_attempted_headings() -> None:
    skill_chunks = {
        "python": [
            _chunk("python", "python > GIL > internals", 1),
            _chunk("python", "python > asyncio > event loop", 2),
            _chunk("python", "python > typing > protocols", 3),
        ],
        "go": [
            _chunk("go", "python > GIL > internals", 1),
        ],
    }

    targets = plan_targets(
        skill_chunks=skill_chunks,
        existing_counts={"python": 3, "go": 4},
        cards_per_skill=5,
        target_tier=1,
        target_split="all",
        exclude_targets={("python", "python > GIL > internals")},
    )

    assert targets == [
        ("python", "python > asyncio > event loop"),
        ("python", "python > typing > protocols"),
        ("go", "python > GIL > internals"),
    ]


class _ScriptedRunner:
    """Fake CardBuildRunner that records planned targets and scripts cards_created per pass."""

    def __init__(
        self,
        *,
        card_bank: FakeCardBank,
        job_repo: FakeJobRepository,
        cards_per_pass: list[int],
    ) -> None:
        self._card_bank = card_bank
        self._job_repo = job_repo
        self._cards_per_pass = list(cards_per_pass)
        self.calls: list[list[tuple[str, str]]] = []

    async def run(
        self,
        *,
        targets: list[tuple[str, str]],
        job_id: str | None = None,
        max_budget_usd: float | None = None,
        cards_per_skill: int | None = None,
        predictions_path: Path | None = None,
        concurrency: int = 1,
    ) -> CardBuildReport:
        del max_budget_usd, cards_per_skill, predictions_path, concurrency
        pass_idx = len(self.calls)
        self.calls.append(list(targets))
        resolved_job_id = job_id or f"job_pass_{pass_idx + 1}"

        # Record every attempted target in build_job_items, just like CardBuildRunner
        for idx, (skill_id, heading) in enumerate(targets):
            await self._job_repo.upsert_item(
                BuildJobItem(
                    item_id=f"item_{pass_idx}_{idx}",
                    job_id=resolved_job_id,
                    target_key=make_target_key(skill_id, heading),
                    status=BuildJobStatus.COMPLETED,
                )
            )

        to_create = self._cards_per_pass[pass_idx] if pass_idx < len(self._cards_per_pass) else 0
        for idx in range(to_create):
            skill_id = targets[min(idx, len(targets) - 1)][0]
            await self._card_bank.save_card(
                Card(
                    card_id=f"card_{pass_idx}_{idx}",
                    skill_ids=(skill_id,),
                    kind=CardKind.MAIN,
                    difficulty=2,
                    question_text=f"Q {pass_idx}_{idx}",
                )
            )

        return CardBuildReport(
            job_id=resolved_job_id,
            total_targets=len(targets),
            processed_targets=len(targets),
            skipped_resumed=0,
            cards_created=to_create,
            cards_verified=to_create,
            cards_merged=0,
            cards_dropped=len(targets) - to_create,
            items_skipped_weak=0,
            failed_items=0,
            total_cost_usd=0.05,
            budget_exceeded=False,
            status=BuildJobStatus.COMPLETED,
            total_nuggets=to_create * 3,
        )


async def test_pass_loop_excludes_previous_attempts_and_stops_on_no_progress() -> None:
    card_bank = FakeCardBank()
    job_repo = FakeJobRepository()
    # Pre-seed an already-attempted heading from an earlier job
    await job_repo.upsert_item(
        BuildJobItem(
            item_id="old_1",
            job_id="prior_job",
            target_key=make_target_key("python", "python > h0"),
            status=BuildJobStatus.FAILED,
        )
    )

    skill_chunks = {
        "python": [_chunk("python", f"python > h{i}", i) for i in range(6)],
    }
    # Pass 1 creates 1 card; pass 2 creates 0 cards -> loop must stop after pass 2 even with N=5
    runner = _ScriptedRunner(
        card_bank=card_bank,
        job_repo=job_repo,
        cards_per_pass=[1, 0, 1],
    )

    result = await cli.run_build_cards_passes(
        runner=runner,
        card_bank=card_bank,
        job_repo=job_repo,
        skill_chunks=skill_chunks,
        skills=["python"],
        cards_per_skill=2,
        target_tier=1,
        target_split="all",
        job_id="topup",
        max_budget_usd=1.0,
        until_complete=5,
    )

    assert result["passes_run"] == 2
    assert result["stop_reason"] == "no_progress"
    assert result["cards_created"] == 1
    assert isinstance(result["passes"], list)
    assert len(result["passes"]) == 2

    # Pass 1 skipped h0 (from prior_job) and planned h1, h2
    assert runner.calls[0] == [("python", "python > h1"), ("python", "python > h2")]
    # Pass 2 skipped h0, h1, h2 and only needed 1 more card -> planned h3
    assert runner.calls[1] == [("python", "python > h3")]


async def test_pass_loop_stops_early_when_all_skills_complete() -> None:
    card_bank = FakeCardBank()
    job_repo = FakeJobRepository()
    skill_chunks = {
        "python": [_chunk("python", f"python > h{i}", i) for i in range(5)],
    }
    # Pass 1 creates 2 cards -> reaches cards_per_skill=2, pass 2 should not run
    runner = _ScriptedRunner(
        card_bank=card_bank,
        job_repo=job_repo,
        cards_per_pass=[2],
    )

    result = await cli.run_build_cards_passes(
        runner=runner,
        card_bank=card_bank,
        job_repo=job_repo,
        skill_chunks=skill_chunks,
        skills=["python"],
        cards_per_skill=2,
        target_tier=1,
        target_split="all",
        until_complete=4,
    )

    assert result["passes_run"] == 1
    assert result["stop_reason"] == "all_skills_complete"
    assert result["cards_created"] == 2
    assert len(runner.calls) == 1
