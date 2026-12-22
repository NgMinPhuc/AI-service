"""Resumable offline runner for the Corrective RAG card-build workflow."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ai_service.application.card_build.graph import build_card_graph
from ai_service.application.card_build.nodes import CardBuildDeps
from ai_service.application.card_build.state import CardBuildState
from ai_service.domain.errors import BudgetExceededError
from ai_service.domain.models import (
    BuildJob,
    BuildJobItem,
    BuildJobStatus,
    BuildJobType,
    CardKind,
)
from ai_service.domain.ports import JobRepository


@dataclass(frozen=True)
class CardBuildReport:
    """Summary metrics for a card-build job run."""

    job_id: str
    total_targets: int
    processed_targets: int
    skipped_resumed: int
    cards_created: int
    cards_verified: int
    cards_merged: int
    cards_dropped: int
    items_skipped_weak: int
    failed_items: int
    total_cost_usd: float
    budget_exceeded: bool
    status: BuildJobStatus
    total_nuggets: int = 0

    @property
    def pass_rate(self) -> float:
        return self.cards_verified / self.processed_targets if self.processed_targets > 0 else 0.0

    @property
    def avg_nuggets_per_card(self) -> float:
        return self.total_nuggets / self.cards_created if self.cards_created > 0 else 0.0

    @property
    def cost_per_card_usd(self) -> float:
        return self.total_cost_usd / self.cards_created if self.cards_created > 0 else 0.0


def make_target_key(skill_id: str, heading_path: str) -> str:
    """Deterministic checkpoint key for build_job_items."""
    return f"{skill_id}::{heading_path}"


def parse_target_key(target_key: str) -> tuple[str, str] | None:
    """Parse a build_job_items target_key back into (skill_id, heading_path)."""
    if "::" not in target_key:
        return None
    skill_id, heading_path = target_key.split("::", 1)
    return (skill_id, heading_path)


def _append_prediction(predictions_path: Path | None, record: dict[str, Any]) -> None:
    """Append a single item record to predictions.jsonl immediately as it finishes."""
    if predictions_path is None:
        return
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    with predictions_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


class CardBuildRunner:
    """Runs the LangGraph card-build workflow over (skill_id, heading_path) targets.

    Supports:
      - Resume via `build_job_items` (skips already-completed targets without duplicates)
      - Per-job USD budget ceiling (clean stop before exceeding ceiling)
      - Per-skill main-card cap (`config.cards_per_skill`, default 5)
    """

    def __init__(self, deps: CardBuildDeps, job_repo: JobRepository) -> None:
        self._deps = deps
        self._job_repo = job_repo
        self._graph = build_card_graph(deps)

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
        budget_limit = (
            self._deps.config.max_budget_usd if max_budget_usd is None else max_budget_usd
        )
        effective_cards_per_skill = (
            self._deps.config.cards_per_skill
            if cards_per_skill is None or cards_per_skill <= 0
            else cards_per_skill
        )
        resolved_job_id = job_id or f"job_{uuid.uuid4().hex[:12]}"
        existing_job = await self._job_repo.get_job(resolved_job_id)

        now = datetime.now(UTC)
        if existing_job is None:
            job = BuildJob(
                job_id=resolved_job_id,
                job_type=BuildJobType.CARD_BANK,
                status=BuildJobStatus.RUNNING,
                total_items=len(targets),
                started_at=now,
            )
            await self._job_repo.create_job(job)
            accumulated_cost = 0.0
            cards_created = 0
            cards_verified = 0
            processed = 0
            failed = 0
        else:
            accumulated_cost = existing_job.estimated_cost_usd
            cards_created = existing_job.cards_created
            cards_verified = existing_job.cards_verified
            processed = existing_job.processed_items
            failed = existing_job.failed_items
            job = BuildJob(
                job_id=resolved_job_id,
                job_type=existing_job.job_type,
                status=BuildJobStatus.RUNNING,
                total_items=max(existing_job.total_items, len(targets)),
                processed_items=processed,
                failed_items=failed,
                cards_created=cards_created,
                cards_verified=cards_verified,
                estimated_cost_usd=accumulated_cost,
                started_at=existing_job.started_at or now,
            )
            await self._job_repo.update_job(job)

        completed_keys = {
            item.target_key
            for item in await self._job_repo.list_items(resolved_job_id)
            if item.status == BuildJobStatus.COMPLETED
        }

        # Track main-card counts per skill from CardBank
        skill_counts: dict[str, int] = {}
        for skill_id, _ in targets:
            if skill_id not in skill_counts:
                _, count = await self._deps.card_bank.list_cards(
                    skill_id=skill_id,
                    kind=CardKind.MAIN,
                    include_rejected=False,
                    limit=1,
                    offset=0,
                )
                skill_counts[skill_id] = count

        skipped_resumed = 0
        cards_merged = 0
        cards_dropped = 0
        items_skipped_weak = 0
        total_nuggets = 0
        budget_exceeded = False
        budget_error_reason = ""

        effective_concurrency = max(1, concurrency)
        sem = asyncio.Semaphore(effective_concurrency)
        state_lock = asyncio.Lock()

        async def _process_target(skill_id: str, heading_path: str) -> None:
            nonlocal accumulated_cost, cards_created, cards_verified, processed, failed
            nonlocal skipped_resumed, cards_merged, cards_dropped, items_skipped_weak
            nonlocal total_nuggets, budget_exceeded, budget_error_reason

            target_key = make_target_key(skill_id, heading_path)
            async with sem:
                async with state_lock:
                    if budget_exceeded:
                        return
                    if target_key in completed_keys:
                        skipped_resumed += 1
                        return
                    if skill_counts.get(skill_id, 0) >= effective_cards_per_skill:
                        await self._job_repo.upsert_item(
                            BuildJobItem(
                                item_id=f"item_{uuid.uuid4().hex[:12]}",
                                job_id=resolved_job_id,
                                target_key=target_key,
                                status=BuildJobStatus.COMPLETED,
                                metadata={"outcome": "skill_cap_reached"},
                            )
                        )
                        completed_keys.add(target_key)
                        return
                    if accumulated_cost >= budget_limit:
                        budget_exceeded = True
                        budget_error_reason = (
                            f"Budget exceeded: ${accumulated_cost:.4f} >= ${budget_limit:.4f}"
                        )
                        return

                initial_state: CardBuildState = {
                    "skill_id": skill_id,
                    "heading_path": heading_path,
                    "tier": self._deps.config.target_tier,
                    "split": self._deps.config.target_split,
                    "target_main_cards_per_skill": effective_cards_per_skill,
                }

                try:
                    result: CardBuildState = await self._graph.ainvoke(initial_state)
                except BudgetExceededError as exc:
                    async with state_lock:
                        failed += 1
                        budget_exceeded = True
                        budget_error_reason = (
                            f"Budget exceeded: {exc}" if str(exc) else "Budget exceeded"
                        )
                        await self._job_repo.upsert_item(
                            BuildJobItem(
                                item_id=f"item_{uuid.uuid4().hex[:12]}",
                                job_id=resolved_job_id,
                                target_key=target_key,
                                status=BuildJobStatus.FAILED,
                                error_message=budget_error_reason,
                            )
                        )
                    return
                except Exception as exc:
                    async with state_lock:
                        failed += 1
                        await self._job_repo.upsert_item(
                            BuildJobItem(
                                item_id=f"item_{uuid.uuid4().hex[:12]}",
                                job_id=resolved_job_id,
                                target_key=target_key,
                                status=BuildJobStatus.FAILED,
                                error_message=str(exc),
                            )
                        )
                        _append_prediction(
                            predictions_path,
                            {
                                "job_id": resolved_job_id,
                                "target_key": target_key,
                                "skill_id": skill_id,
                                "heading_path": heading_path,
                                "outcome": "failed",
                                "error_message": str(exc),
                            },
                        )
                    return

                item_cost = float(result.get("cost_usd", 0.0))
                outcome = str(result.get("status", "dropped"))
                drop_reason = str(result.get("drop_reason") or result.get("skip_reason") or "")
                nugget_verdicts = [
                    {
                        "verdict": n["verdict"],
                        "probe_ok": bool(n.get("probe_verified", True)),
                        "diagnose_ok": bool(n.get("diagnose_verified", True)),
                        "term_overlap_ok": bool(n.get("term_overlap_ok", False)),
                        "reason": str(n.get("reason", "")),
                    }
                    for n in result.get("verified_nuggets", [])
                ]

                async with state_lock:
                    accumulated_cost += item_cost
                    processed += 1
                    if outcome == "stored":
                        cards_created += 1
                        cards_verified += 1
                        skill_counts[skill_id] = skill_counts.get(skill_id, 0) + 1
                        stored = result.get("stored_cards") or []
                        total_nuggets += sum(
                            len(c.nuggets) for c in stored if c.kind == CardKind.MAIN
                        )
                    elif outcome == "merged":
                        cards_merged += 1
                    elif outcome == "skipped":
                        items_skipped_weak += 1
                    else:
                        cards_dropped += 1

                    await self._job_repo.upsert_item(
                        BuildJobItem(
                            item_id=f"item_{uuid.uuid4().hex[:12]}",
                            job_id=resolved_job_id,
                            target_key=target_key,
                            status=BuildJobStatus.COMPLETED,
                            metadata={
                                "outcome": outcome,
                                "cost_usd": f"{item_cost:.6f}",
                                "skip_reason": str(result.get("skip_reason") or ""),
                                "drop_reason": drop_reason,
                                "nugget_verdicts": json.dumps(
                                    nugget_verdicts, ensure_ascii=False
                                ),
                            },
                        )
                    )
                    _append_prediction(
                        predictions_path,
                        {
                            "job_id": resolved_job_id,
                            "target_key": target_key,
                            "skill_id": skill_id,
                            "heading_path": heading_path,
                            "outcome": outcome,
                            "cost_usd": round(item_cost, 6),
                            "drop_reason": drop_reason,
                            "nugget_verdicts": nugget_verdicts,
                        },
                    )
                    completed_keys.add(target_key)

                    if accumulated_cost >= budget_limit:
                        budget_exceeded = True
                        budget_error_reason = (
                            f"Budget exceeded: ${accumulated_cost:.4f} >= ${budget_limit:.4f}"
                        )

        if effective_concurrency == 1:
            for skill_id, heading_path in targets:
                await _process_target(skill_id, heading_path)
                if budget_exceeded:
                    break
        else:
            await asyncio.gather(*(_process_target(s, h) for s, h in targets))

        final_status = BuildJobStatus.FAILED if budget_exceeded else BuildJobStatus.COMPLETED
        error_msg = budget_error_reason if budget_exceeded else ""
        final_job = BuildJob(
            job_id=resolved_job_id,
            job_type=BuildJobType.CARD_BANK,
            status=final_status,
            total_items=len(targets),
            processed_items=processed,
            failed_items=failed,
            cards_created=cards_created,
            cards_verified=cards_verified,
            estimated_cost_usd=accumulated_cost,
            error_message=error_msg,
            started_at=job.started_at,
            finished_at=datetime.now(UTC),
        )
        await self._job_repo.update_job(final_job)

        return CardBuildReport(
            job_id=resolved_job_id,
            total_targets=len(targets),
            processed_targets=processed,
            skipped_resumed=skipped_resumed,
            cards_created=cards_created,
            cards_verified=cards_verified,
            cards_merged=cards_merged,
            cards_dropped=cards_dropped,
            items_skipped_weak=items_skipped_weak,
            failed_items=failed,
            total_cost_usd=accumulated_cost,
            budget_exceeded=budget_exceeded,
            status=final_status,
            total_nuggets=total_nuggets,
        )
