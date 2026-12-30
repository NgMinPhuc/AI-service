"""Question plan at session start: shortlist, model choice, and fallback to the rules."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest

from ai_service.application.session.init import init_session
from ai_service.application.session.proto_mapper import (
    profile_from_proto,
    session_state_from_proto,
    session_state_to_proto,
)
from ai_service.application.session.question_plan import plan_questions, shortlist_cards
from ai_service.domain.models import Card, CardKind, TurnCost
from ai_service.domain.policy import CandidateProfile, JdSkill, SessionState, init_session_state
from ai_service.domain.policy.picker import pick_opening_card
from ai_service.infrastructure.postgres.card_bank import InMemoryCardBank
from gen.common import common_pb2


def _card(card_id: str, skill: str, difficulty: int = 1, **kw: Any) -> Card:
    return Card(
        card_id=card_id,
        skill_ids=(skill,),
        kind=CardKind.MAIN,
        question_text=f"Question {card_id}?",
        difficulty=difficulty,
        **kw,
    )


class _PlanLLM:
    def __init__(self, *picks: object, delay: float = 0.0, error: Exception | None = None) -> None:
        self._picks = list(picks)
        self._delay = delay
        self._error = error
        self.prompts: list[str] = []
        self.kinds: list[str] = []

    async def generate_json(
        self, *, user_prompt: str, usage_kind: str = "L1", **_: Any
    ) -> tuple[dict[str, Any], TurnCost]:
        self.prompts.append(user_prompt)
        self.kinds.append(usage_kind)
        await asyncio.sleep(self._delay)
        if self._error:
            raise self._error
        return {"picks": self._picks[min(len(self.prompts), len(self._picks)) - 1]}, TurnCost()


def _profile(skills: Sequence[str]) -> CandidateProfile:
    return CandidateProfile(
        cv_id="cv",
        jd_id="jd",
        jd_skills=tuple(JdSkill(skill_id=s) for s in skills),
        jd_title="Backend Engineer",
        jd_text="Build payment APIs.",
    )


async def _setup(skills: Sequence[str]) -> tuple[InMemoryCardBank, SessionState]:
    """Two cards per skill at the opening difficulty: <skill>1 and <skill>2."""
    state = init_session_state("s-1", _profile(skills), skills)
    bank = InMemoryCardBank()
    for s in skills:
        for n in (1, 2):
            await bank.save_card(_card(f"{s}{n}", s, state.skill_states[s].current_difficulty))
    return bank, state


def test_shortlist_nearest_difficulty_then_most_typical() -> None:
    cards = [
        _card("far", "sql", 5, embedding=(1.0, 0.0)),
        _card("odd", "sql", 2, embedding=(0.0, 1.0)),
        _card("typical", "sql", 2, embedding=(3.0, 0.1)),
        _card("no_vector", "sql", 2),
        _card("other", "go", 2, embedding=(1.0, 0.0)),
    ]
    got = shortlist_cards(cards, skill_id="sql", difficulty=2)
    assert [c.card_id for c in got] == ["typical", "odd", "no_vector"]
    got = shortlist_cards(cards, skill_id="sql", difficulty=2, limit=1)
    assert [c.card_id for c in got] == ["typical"]


def test_shortlist_reuses_old_cards_only_when_nothing_is_new() -> None:
    cards = [_card("a", "sql"), _card("b", "sql")]
    got = shortlist_cards(cards, skill_id="sql", difficulty=1, prior_asked_ids=("a",))
    assert [c.card_id for c in got] == ["b"]
    got = shortlist_cards(cards, skill_id="sql", difficulty=1, prior_asked_ids=("a", "b"))
    assert [c.card_id for c in got] == ["a", "b"]


@pytest.mark.asyncio
async def test_valid_plan_sets_cards_and_drops_job_text() -> None:
    bank, state = await _setup(["a", "b", "c"])
    llm = _PlanLLM([5, 1, 2])  # pool: a1 a2 b1 b2 c1 c2
    planned = await plan_questions(state, card_picker=bank, llm_client=llm, model_id="m")  # type: ignore[arg-type]
    chosen = dict(zip(planned.skill_queue, planned.planned_card_ids, strict=True))
    assert chosen == {"a": "a2", "b": "b1", "c": "c2"}
    assert planned.skill_queue == state.skill_queue
    assert llm.kinds == ["L6"]
    assert "Backend Engineer" in llm.prompts[0] and "Build payment APIs." in llm.prompts[0]
    assert (planned.profile.jd_title, planned.profile.jd_text) == ("", "")


@pytest.mark.asyncio
async def test_planned_skills_come_first_when_queue_is_longer_than_plan() -> None:
    skills = list("abcdefgh")
    bank, state = await _setup(skills)
    llm = _PlanLLM([4, 6, 8, 10, 12, 14])  # first card of c..h
    planned = await plan_questions(state, card_picker=bank, llm_client=llm, model_id="m")  # type: ignore[arg-type]
    assert planned.skill_queue == tuple("cdefghab")
    assert planned.planned_card_ids == ("c1", "d1", "e1", "f1", "g1", "h1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [None, "0,2", [0], [0, 1], [0, 0], [0, 99], [-1, 2], [True, 2], [0, 2, 3]],
)
async def test_invalid_picks_fall_back_to_rules_after_two_tries(bad: object) -> None:
    bank, state = await _setup(["a", "b"])
    llm = _PlanLLM(bad)
    planned = await plan_questions(state, card_picker=bank, llm_client=llm, model_id="m")  # type: ignore[arg-type]
    assert len(llm.prompts) == 2
    assert planned.planned_card_ids == ()
    assert planned.skill_queue == state.skill_queue


@pytest.mark.asyncio
async def test_second_try_is_used() -> None:
    bank, state = await _setup(["a", "b"])
    llm = _PlanLLM([0], [1, 2])
    planned = await plan_questions(state, card_picker=bank, llm_client=llm, model_id="m")  # type: ignore[arg-type]
    assert planned.planned_card_ids == ("a2", "b1")


@pytest.mark.asyncio
@pytest.mark.parametrize("llm", [_PlanLLM([0, 2], delay=5), _PlanLLM(error=RuntimeError("down"))])
async def test_slow_or_failing_model_does_not_stop_the_interview(llm: _PlanLLM) -> None:
    bank, state = await _setup(["a", "b"])
    planned = await plan_questions(
        state,
        card_picker=bank,
        llm_client=llm,  # type: ignore[arg-type]
        model_id="m",
        timeout_seconds=0.05,
    )
    assert planned.planned_card_ids == ()
    assert planned.profile.jd_text == ""


@pytest.mark.asyncio
async def test_single_skill_makes_no_call() -> None:
    bank, state = await _setup(["a"])
    llm = _PlanLLM([0])
    planned = await plan_questions(state, card_picker=bank, llm_client=llm, model_id="m")  # type: ignore[arg-type]
    assert llm.prompts == [] and planned.planned_card_ids == ()


@pytest.mark.asyncio
async def test_init_opens_with_the_planned_card() -> None:
    bank, _ = await _setup(["a", "b"])
    state = await init_session(
        session_id="s-1",
        profile=_profile(["a", "b"]),
        card_picker=bank,
        llm_client=_PlanLLM([1, 3]),  # type: ignore[arg-type]
        plan_model_id="m",
    )
    assert state.current_card is not None and state.current_card.card_id == "a2"


@pytest.mark.asyncio
async def test_unusable_planned_card_falls_back_to_rules() -> None:
    bank, _ = await _setup(["a"])

    async def _open(planned: tuple[str, ...], asked: tuple[str, ...] = ()) -> str:
        card = await pick_opening_card(
            bank,
            skill_index=0,
            skill_id="a",
            difficulty=1,
            planned_card_ids=planned,
            exclude_ids=asked,
            prior_exclude_ids=(),
        )
        assert card is not None
        return card.card_id

    assert await _open(("a2",)) == "a2"
    assert await _open(("a2",), asked=("a2",)) == "a1"
    assert await _open(("missing",)) == "a1"
    assert await _open(()) == "a1"
    await bank.reject_card("a2", "bad")
    assert await _open(("a2",)) == "a1"


def test_plan_survives_proto_and_job_text_is_read_from_profile() -> None:
    state = replace(
        init_session_state("s-1", _profile(["a"]), ["a"]),
        planned_card_ids=("a2",),
    )
    assert session_state_from_proto(session_state_to_proto(state)).planned_card_ids == ("a2",)
    profile = profile_from_proto(common_pb2.CandidateProfile(jd_title="Dev", jd_text="Code."))
    assert (profile.jd_title, profile.jd_text) == ("Dev", "Code.")
