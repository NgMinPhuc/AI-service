"""Postgres CardBank implementation (psycopg3 async) + in-memory helper."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from datetime import UTC, datetime

import psycopg

from ai_service.domain.errors import NotFoundError
from ai_service.domain.models import Card, CardKind, L3Verdict, Nugget, NuggetImportance
from ai_service.domain.policy.picker import select_card_from_pool


def _format_halfvec(embedding: Sequence[float] | None) -> str | None:
    if embedding is None:
        return None
    return "[" + ",".join(f"{x:.6f}" for x in embedding) + "]"


def _parse_halfvec(value: object) -> tuple[float, ...] | None:
    """Parse pgvector text output (`[0.1,0.2]`) selected as `embedding::text`."""
    if value is None:
        return None
    body = str(value).strip().strip("[]")
    return tuple(float(x) for x in body.split(",")) if body else None


class PostgresCardBank:
    """Postgres-backed CardBank + CardPicker using psycopg3 async connections."""

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    async def save_card(self, card: Card) -> None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
        ):
            await conn.execute(
                """
                INSERT INTO cards (
                    card_id, skill_ids, kind, question_text, difficulty,
                    parent_card_id, embedding, rejected_at, rejected_reason
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::halfvec, %s, %s)
                ON CONFLICT (card_id) DO UPDATE SET
                    skill_ids = EXCLUDED.skill_ids,
                    kind = EXCLUDED.kind,
                    question_text = EXCLUDED.question_text,
                    difficulty = EXCLUDED.difficulty,
                    parent_card_id = EXCLUDED.parent_card_id,
                    embedding = COALESCE(EXCLUDED.embedding, cards.embedding),
                    rejected_at = EXCLUDED.rejected_at,
                    rejected_reason = EXCLUDED.rejected_reason
                """,
                (
                    card.card_id,
                    list(card.skill_ids),
                    card.kind.value,
                    card.question_text,
                    card.difficulty,
                    card.parent_card_id,
                    _format_halfvec(card.embedding),
                    card.rejected_at,
                    card.rejected_reason,
                ),
            )
            for nugget in card.nuggets:
                await conn.execute(
                    """
                    INSERT INTO nuggets (
                        nugget_id, card_id, text, importance,
                        chunk_ids, verified, verdict
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (nugget_id) DO UPDATE SET
                        text = EXCLUDED.text,
                        importance = EXCLUDED.importance,
                        chunk_ids = EXCLUDED.chunk_ids,
                        verified = EXCLUDED.verified,
                        verdict = EXCLUDED.verdict
                    """,
                    (
                        nugget.nugget_id,
                        card.card_id,
                        nugget.text,
                        nugget.importance.value,
                        list(nugget.chunk_ids),
                        nugget.verified,
                        nugget.verdict.value if nugget.verdict else None,
                    ),
                )

    async def get_card(self, card_id: str) -> Card | None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT card_id, skill_ids, kind, question_text, difficulty,
                       parent_card_id, rejected_at, rejected_reason, created_at,
                       embedding::text
                FROM cards
                WHERE card_id = %s
                """,
                (card_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            nuggets = await self._load_nuggets(cur, [card_id])
            return self._row_to_card(row, nuggets.get(card_id, ()))

    async def list_cards(
        self,
        *,
        skill_id: str | None = None,
        kind: CardKind | None = None,
        include_rejected: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Card], int]:
        clauses: list[str] = []
        params: list[object] = []

        if skill_id is not None:
            clauses.append("%s = ANY(skill_ids)")
            params.append(skill_id)
        if kind is not None:
            clauses.append("kind = %s")
            params.append(kind.value)
        if not include_rejected:
            clauses.append("rejected_at IS NULL")

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""

        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(f"SELECT COUNT(*) FROM cards {where_sql}", params)
            count_row = await cur.fetchone()
            total = int(count_row[0]) if count_row else 0

            await cur.execute(
                f"""
                SELECT card_id, skill_ids, kind, question_text, difficulty,
                       parent_card_id, rejected_at, rejected_reason, created_at,
                       embedding::text
                FROM cards
                {where_sql}
                ORDER BY card_id ASC
                LIMIT %s OFFSET %s
                """,
                [*params, limit, offset],
            )
            rows = await cur.fetchall()
            card_ids = [r[0] for r in rows]
            nuggets_map = await self._load_nuggets(cur, card_ids)
            cards = [self._row_to_card(r, nuggets_map.get(r[0], ())) for r in rows]
            return cards, total

    async def reject_card(self, card_id: str, reason: str) -> Card:
        now = datetime.now(tz=UTC)
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.transaction(),
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                UPDATE cards
                SET rejected_at = %s, rejected_reason = %s
                WHERE card_id = %s
                RETURNING card_id, skill_ids, kind, question_text, difficulty,
                          parent_card_id, rejected_at, rejected_reason, created_at,
                          embedding::text
                """,
                (now, reason, card_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise NotFoundError(f"Card not found: {card_id}")
            nuggets_map = await self._load_nuggets(cur, [card_id])
            return self._row_to_card(row, nuggets_map.get(card_id, ()))

    async def available_skills(self, skill_ids: Sequence[str]) -> set[str]:
        if not skill_ids:
            return set()
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT DISTINCT unnest(skill_ids) AS sid
                FROM cards
                WHERE rejected_at IS NULL
                  AND skill_ids && %s::text[]
                """,
                (list(skill_ids),),
            )
            rows = await cur.fetchall()
            wanted = set(skill_ids)
            return {str(r[0]) for r in rows if str(r[0]) in wanted}

    async def list_main_cards(self, skill_ids: Sequence[str]) -> list[Card]:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT card_id, skill_ids, kind, question_text, difficulty,
                       parent_card_id, rejected_at, rejected_reason, created_at,
                       embedding::text
                FROM cards
                WHERE rejected_at IS NULL
                  AND kind = %s
                  AND skill_ids && %s::text[]
                ORDER BY card_id ASC
                """,
                (CardKind.MAIN.value, list(skill_ids)),
            )
            return [self._row_to_card(row, ()) for row in await cur.fetchall()]

    async def pick(
        self,
        *,
        skill_id: str,
        kind: CardKind,
        difficulty: int,
        exclude_ids: Collection[str] = (),
        prior_exclude_ids: Collection[str] = (),
        parent_card_id: str | None = None,
        target_nugget_id: str | None = None,
    ) -> Card | None:
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT card_id, skill_ids, kind, question_text, difficulty,
                       parent_card_id, rejected_at, rejected_reason, created_at,
                       embedding::text
                FROM cards
                WHERE rejected_at IS NULL
                  AND %s = ANY(skill_ids)
                  AND kind = %s
                """,
                (skill_id, kind.value),
            )
            rows = await cur.fetchall()
            if not rows:
                return None
            card_ids = [r[0] for r in rows]
            nuggets_map = await self._load_nuggets(cur, card_ids)
            pool = [self._row_to_card(r, nuggets_map.get(r[0], ())) for r in rows]
            return select_card_from_pool(
                pool,
                skill_id=skill_id,
                kind=kind,
                difficulty=difficulty,
                exclude_ids=exclude_ids,
                prior_exclude_ids=prior_exclude_ids,
                parent_card_id=parent_card_id,
                target_nugget_id=target_nugget_id,
            )

    async def list_follow_ups(
        self,
        *,
        parent_card_id: str,
        kind: CardKind,
        exclude_ids: Collection[str] = (),
    ) -> list[Card]:
        excluded = set(exclude_ids)
        async with (
            await psycopg.AsyncConnection.connect(self._database_url) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT card_id, skill_ids, kind, question_text, difficulty,
                       parent_card_id, rejected_at, rejected_reason, created_at,
                       embedding::text
                FROM cards
                WHERE rejected_at IS NULL
                  AND parent_card_id = %s
                  AND kind = %s
                ORDER BY card_id ASC
                """,
                (parent_card_id, kind.value),
            )
            rows = [r for r in await cur.fetchall() if str(r[0]) not in excluded]
            if not rows:
                return []
            card_ids = [str(r[0]) for r in rows]
            nuggets_map = await self._load_nuggets(cur, card_ids)
            return [self._row_to_card(r, nuggets_map.get(str(r[0]), ())) for r in rows]

    async def _load_nuggets(
        self,
        cur: psycopg.AsyncCursor[tuple[object, ...]],
        card_ids: Sequence[str],
    ) -> dict[str, tuple[Nugget, ...]]:
        if not card_ids:
            return {}
        await cur.execute(
            """
            SELECT nugget_id, card_id, text, importance, chunk_ids, verified, verdict
            FROM nuggets
            WHERE card_id = ANY(%s::text[])
            ORDER BY created_at ASC, nugget_id ASC
            """,
            (list(card_ids),),
        )
        rows = await cur.fetchall()
        grouped: dict[str, list[Nugget]] = {}
        for r in rows:
            verdict_val = L3Verdict(str(r[6])) if r[6] is not None else None
            nugget = Nugget(
                nugget_id=str(r[0]),
                card_id=str(r[1]),
                text=str(r[2]),
                importance=NuggetImportance(str(r[3])),
                chunk_ids=tuple(str(c) for c in (r[4] or ())),  # type: ignore[attr-defined]
                verified=bool(r[5]),
                verdict=verdict_val,
            )
            grouped.setdefault(nugget.card_id, []).append(nugget)
        return {cid: tuple(ns) for cid, ns in grouped.items()}

    @staticmethod
    def _row_to_card(row: tuple[object, ...], nuggets: tuple[Nugget, ...]) -> Card:
        return Card(
            card_id=str(row[0]),
            skill_ids=tuple(str(s) for s in (row[1] or ())),  # type: ignore[attr-defined]
            kind=CardKind(str(row[2])),
            question_text=str(row[3]),
            difficulty=int(str(row[4])),
            parent_card_id=str(row[5]) if row[5] is not None else None,
            nuggets=nuggets,
            rejected_at=row[6] if isinstance(row[6], datetime) else None,
            rejected_reason=str(row[7]) if row[7] is not None else None,
            created_at=row[8] if isinstance(row[8], datetime) else None,
            embedding=_parse_halfvec(row[9]),
        )


class InMemoryCardBank:
    """In-memory CardBank + CardPicker for deterministic tests and local dev."""

    def __init__(self, cards: Sequence[Card] = ()) -> None:
        self._cards: dict[str, Card] = {c.card_id: c for c in cards}

    async def save_card(self, card: Card) -> None:
        self._cards[card.card_id] = card

    async def get_card(self, card_id: str) -> Card | None:
        return self._cards.get(card_id)

    async def list_cards(
        self,
        *,
        skill_id: str | None = None,
        kind: CardKind | None = None,
        include_rejected: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Card], int]:
        filtered = [
            c
            for c in self._cards.values()
            if (include_rejected or not c.is_rejected)
            and (skill_id is None or skill_id in c.skill_ids)
            and (kind is None or c.kind == kind)
        ]
        filtered.sort(key=lambda c: c.card_id)
        total = len(filtered)
        return filtered[offset : offset + limit], total

    async def reject_card(self, card_id: str, reason: str) -> Card:
        card = self._cards.get(card_id)
        if card is None:
            raise NotFoundError(f"Card not found: {card_id}")
        updated = replace(card, rejected_at=datetime.now(tz=UTC), rejected_reason=reason)
        self._cards[card_id] = updated
        return updated

    async def available_skills(self, skill_ids: Sequence[str]) -> set[str]:
        wanted = set(skill_ids)
        found: set[str] = set()
        for card in self._cards.values():
            if card.is_rejected:
                continue
            for sid in card.skill_ids:
                if sid in wanted:
                    found.add(sid)
        return found

    async def list_main_cards(self, skill_ids: Sequence[str]) -> list[Card]:
        wanted = set(skill_ids)
        return sorted(
            (
                c
                for c in self._cards.values()
                if c.kind == CardKind.MAIN
                and not c.is_rejected
                and wanted.intersection(c.skill_ids)
            ),
            key=lambda c: c.card_id,
        )

    async def pick(
        self,
        *,
        skill_id: str,
        kind: CardKind,
        difficulty: int,
        exclude_ids: Collection[str] = (),
        prior_exclude_ids: Collection[str] = (),
        parent_card_id: str | None = None,
        target_nugget_id: str | None = None,
    ) -> Card | None:
        return select_card_from_pool(
            list(self._cards.values()),
            skill_id=skill_id,
            kind=kind,
            difficulty=difficulty,
            exclude_ids=exclude_ids,
            prior_exclude_ids=prior_exclude_ids,
            parent_card_id=parent_card_id,
            target_nugget_id=target_nugget_id,
        )

    async def list_follow_ups(
        self,
        *,
        parent_card_id: str,
        kind: CardKind,
        exclude_ids: Collection[str] = (),
    ) -> list[Card]:
        excluded = set(exclude_ids)
        cards = [
            c
            for c in self._cards.values()
            if (not c.is_rejected)
            and c.parent_card_id == parent_card_id
            and c.kind == kind
            and c.card_id not in excluded
        ]
        cards.sort(key=lambda c: c.card_id)
        return cards
