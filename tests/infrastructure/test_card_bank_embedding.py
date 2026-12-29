"""Card embeddings survive the Postgres round trip."""

from __future__ import annotations

import os
import uuid
from dataclasses import replace
from pathlib import Path

import pytest

from ai_service.domain.models import Card, CardKind
from ai_service.infrastructure.postgres.card_bank import PostgresCardBank, _parse_halfvec
from ai_service.infrastructure.postgres.migrations import run_migrations

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def test_parse_halfvec() -> None:
    assert _parse_halfvec("[0.5,-1,2e-05]") == (0.5, -1.0, 2e-05)
    assert _parse_halfvec(None) is None


@pytest.mark.skipif(
    not os.environ.get("TEST_DATABASE_URL"),
    reason="TEST_DATABASE_URL not set (ParadeDB integration test)",
)
@pytest.mark.asyncio
async def test_embedding_round_trip_and_cv_pick() -> None:
    db_url = os.environ["TEST_DATABASE_URL"]
    await run_migrations(db_url, MIGRATIONS_DIR)
    bank = PostgresCardBank(db_url)
    tag = uuid.uuid4().hex[:8]
    axis0 = (1.0,) + (0.0,) * 511
    axis1 = (0.0, 1.0) + (0.0,) * 510
    first, second = (
        Card(
            card_id=f"{tag}_{name}",
            skill_ids=(f"skill_{tag}",),
            kind=CardKind.MAIN,
            question_text=name,
            difficulty=2,
            embedding=emb,
        )
        for name, emb in (("a", axis0), ("b", axis1))
    )
    await bank.save_card(first)
    await bank.save_card(second)

    loaded = await bank.get_card(first.card_id)
    assert loaded is not None and loaded.embedding == axis0

    # Saving a card again without its embedding must not erase the stored one.
    await bank.save_card(replace(first, question_text="edited", embedding=None))
    loaded = await bank.get_card(first.card_id)
    assert loaded is not None
    assert loaded.question_text == "edited" and loaded.embedding == axis0

    picked = await bank.pick(
        skill_id=f"skill_{tag}", kind=CardKind.MAIN, difficulty=2, cv_embeddings=(axis1,)
    )
    assert picked is not None and picked.card_id == second.card_id
    listed, _ = await bank.list_cards(skill_id=f"skill_{tag}")
    assert [c.embedding for c in listed] == [axis0, axis1]
    rejected = await bank.reject_card(first.card_id, "test")
    assert rejected.embedding == axis0
