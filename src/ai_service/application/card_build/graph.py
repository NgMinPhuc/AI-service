"""LangGraph StateGraph for the Corrective RAG card-build workflow (no LangChain)."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from ai_service.application.card_build.nodes import (
    CardBuildDeps,
    node_dedup,
    node_draft,
    node_drop,
    node_plan,
    node_retrieve,
    node_revise,
    node_store,
    node_verify,
    route_after_verify,
)
from ai_service.application.card_build.state import CardBuildState


def _after_plan(state: CardBuildState) -> str:
    return "end" if state.get("skip_reason") else "retrieve"


def _after_retrieve(state: CardBuildState) -> str:
    return "end" if state.get("skip_reason") else "draft"


def _after_draft(state: CardBuildState) -> str:
    if state.get("skip_reason") or not state.get("draft_nuggets"):
        return "drop"
    return "dedup"


def _after_dedup(state: CardBuildState) -> str:
    return "end" if state.get("is_duplicate") else "verify"


def build_card_graph(deps: CardBuildDeps) -> Any:
    """Compile the fixed Corrective RAG StateGraph with code-based conditional edges."""
    builder: StateGraph[CardBuildState] = StateGraph(CardBuildState)

    async def _plan(state: CardBuildState) -> CardBuildState:
        return await node_plan(state, deps)

    async def _retrieve(state: CardBuildState) -> CardBuildState:
        return await node_retrieve(state, deps)

    async def _draft(state: CardBuildState) -> CardBuildState:
        return await node_draft(state, deps)

    async def _dedup(state: CardBuildState) -> CardBuildState:
        return await node_dedup(state, deps)

    async def _verify(state: CardBuildState) -> CardBuildState:
        return await node_verify(state, deps)

    async def _revise(state: CardBuildState) -> CardBuildState:
        return await node_revise(state, deps)

    async def _store(state: CardBuildState) -> CardBuildState:
        return await node_store(state, deps)

    async def _drop(state: CardBuildState) -> CardBuildState:
        return await node_drop(state, deps)

    def _route_verify(state: CardBuildState) -> str:
        return route_after_verify(
            state,
            max_revisions=deps.config.max_revisions,
            min_nuggets=deps.config.min_nuggets,
        )

    builder.add_node("plan", _plan)
    builder.add_node("retrieve", _retrieve)
    builder.add_node("draft", _draft)
    builder.add_node("dedup", _dedup)
    builder.add_node("verify", _verify)
    builder.add_node("revise", _revise)
    builder.add_node("store", _store)
    builder.add_node("drop", _drop)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges(
        "plan",
        _after_plan,
        {"retrieve": "retrieve", "end": END},
    )
    builder.add_conditional_edges(
        "retrieve",
        _after_retrieve,
        {"draft": "draft", "end": END},
    )
    builder.add_conditional_edges(
        "draft",
        _after_draft,
        {"dedup": "dedup", "drop": "drop"},
    )
    builder.add_conditional_edges(
        "dedup",
        _after_dedup,
        {"verify": "verify", "end": END},
    )
    builder.add_conditional_edges(
        "verify",
        _route_verify,
        {
            "store": "store",
            "expand_and_revise": "revise",
            "revise_from_chunks": "revise",
            "drop": "drop",
        },
    )
    builder.add_edge("revise", "verify")
    builder.add_edge("store", END)
    builder.add_edge("drop", END)

    return builder.compile()
