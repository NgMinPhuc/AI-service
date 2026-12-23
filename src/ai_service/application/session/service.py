"""SessionApplicationService: InitSession, ConductTurn (with LRU idempotency), BuildReport."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from ai_service.application.session.agent_retrieval import (
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    HARD_MAX_TOOL_CALLS,
)
from ai_service.application.session.conduct_turn import (
    DEFAULT_MAX_ANSWER_TOKENS,
    DEFAULT_MIN_ANSWER_TOKENS,
    DEFAULT_RETRIEVE_TOP_K,
    DEFAULT_TAU_OFF,
    ChunkResolver,
    ConductTurnResult,
    ParentChunkResolver,
    RetrievalMode,
    conduct_turn,
)
from ai_service.application.session.init import init_session
from ai_service.application.session.lead_in import (
    DEFAULT_LEAD_IN_THRESHOLD,
    format_question_with_lead_in,
    select_lead_in,
)
from ai_service.application.session.report import build_report_record
from ai_service.domain.models import Chunk, ReportRecord
from ai_service.domain.policy import (
    CandidateProfile,
    CardPicker,
    PolicyConfig,
    SessionReportData,
    SessionState,
)
from ai_service.domain.ports import (
    CardBank,
    Embedder,
    GuardClient,
    LLMClient,
    Reranker,
    Retriever,
    TraceRepository,
)


class IdempotencyCache:
    """In-memory LRU cache with short TTL keyed by request_id (never persisted to DB)."""

    def __init__(self, *, max_size: int = 1024, ttl_seconds: float = 300.0) -> None:
        self._max_size = max(1, max_size)
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._store: OrderedDict[str, tuple[float, ConductTurnResult]] = OrderedDict()

    def get(self, request_id: str) -> ConductTurnResult | None:
        entry = self._store.get(request_id)
        if entry is None:
            return None
        expires_at, result = entry
        if time.monotonic() > expires_at:
            self._store.pop(request_id, None)
            return None
        self._store.move_to_end(request_id)
        return result

    def put(self, request_id: str, result: ConductTurnResult) -> None:
        expires_at = time.monotonic() + self._ttl_seconds
        self._store[request_id] = (expires_at, result)
        self._store.move_to_end(request_id)
        while len(self._store) > self._max_size:
            self._store.popitem(last=False)

    def __len__(self) -> int:
        return len(self._store)


@dataclass(frozen=True)
class InitSessionResult:
    """Outcome of InitSession ready for protobuf serialization."""

    state: SessionState
    first_question: str
    out_of_kb_skills: tuple[tuple[str, str], ...]
    first_question_sources: tuple[Chunk, ...]


@dataclass(frozen=True)
class BuildReportResult:
    """Outcome of BuildReport with hydrated study material chunks and 3-view ReportRecord."""

    report: SessionReportData
    chunk_lookup: dict[str, Chunk]
    skill_names: dict[str, str]
    record: ReportRecord | None = None


class SessionApplicationService:
    """Coordinates stateless session RPCs (InitSession, ConductTurn, BuildReport)."""

    def __init__(
        self,
        *,
        card_picker: CardPicker,
        embedder: Embedder,
        retriever: Retriever,
        reranker: Reranker,
        llm_client: LLMClient,
        guard_client: GuardClient,
        l1_model_id: str = "anthropic.claude-haiku-5-5",
        card_bank: CardBank | None = None,
        trace_repo: TraceRepository | None = None,
        chunk_resolver: ChunkResolver | None = None,
        parent_chunk_resolver: ParentChunkResolver | None = None,
        report_chunk_resolver: ChunkResolver | None = None,
        policy_config: PolicyConfig | None = None,
        tau_off: float = DEFAULT_TAU_OFF,
        lead_in_threshold: float = DEFAULT_LEAD_IN_THRESHOLD,
        min_answer_tokens: int = DEFAULT_MIN_ANSWER_TOKENS,
        max_answer_tokens: int = DEFAULT_MAX_ANSWER_TOKENS,
        retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K,
        retrieval_mode: str = RetrievalMode.WORKFLOW,
        agent_max_tool_calls: int = HARD_MAX_TOOL_CALLS,
        agent_timeout_seconds: float = DEFAULT_AGENT_TIMEOUT_SECONDS,
        idempotency_max_size: int = 1024,
        idempotency_ttl_seconds: float = 300.0,
        skill_names: Mapping[str, str] | None = None,
    ) -> None:
        self._card_picker = card_picker
        self._card_bank = card_bank
        self._embedder = embedder
        self._retriever = retriever
        self._reranker = reranker
        self._llm_client = llm_client
        self._guard_client = guard_client
        self._l1_model_id = l1_model_id
        self._trace_repo = trace_repo
        self._chunk_resolver = chunk_resolver
        self._parent_chunk_resolver = parent_chunk_resolver
        # Report citations only: grading and the off-topic threshold do not use this resolver.
        self._report_chunk_resolver = report_chunk_resolver or chunk_resolver
        self._policy_config = policy_config or PolicyConfig()
        self._tau_off = tau_off
        self._lead_in_threshold = lead_in_threshold
        self._min_answer_tokens = min_answer_tokens
        self._max_answer_tokens = max_answer_tokens
        self._retrieve_top_k = retrieve_top_k
        self._retrieval_mode = retrieval_mode
        self._agent_max_tool_calls = agent_max_tool_calls
        self._agent_timeout_seconds = agent_timeout_seconds
        self._idempotency = IdempotencyCache(
            max_size=idempotency_max_size,
            ttl_seconds=idempotency_ttl_seconds,
        )
        self._skill_names: dict[str, str] = dict(skill_names) if skill_names else {}

    async def init_session(
        self,
        *,
        session_id: str,
        profile: CandidateProfile,
        previously_asked_card_ids: Sequence[str] = (),
        max_turns: int | None = None,
    ) -> InitSessionResult:
        """Initialize session state, attach CV lead-in to first card, and resolve sources."""
        state = await init_session(
            session_id=session_id,
            profile=profile,
            card_picker=self._card_picker,
            previously_asked_card_ids=previously_asked_card_ids,
            max_turns=max_turns if (max_turns and max_turns > 0) else None,
            config=self._policy_config,
        )

        first_question = ""
        first_sources: tuple[Chunk, ...] = ()

        if not state.session_finished and state.current_card is not None:
            card_embedding: tuple[float, ...] | None = None
            if self._card_bank is not None:
                full_card = await self._card_bank.get_card(state.current_card.card_id)
                if full_card is not None:
                    card_embedding = full_card.embedding

            lead = select_lead_in(
                card_embedding,
                state.profile.cv_passages,
                threshold=self._lead_in_threshold,
            )
            updated_card = replace(
                state.current_card,
                lead_in_text=lead.lead_in_text,
                cv_passage_id=lead.cv_passage_id,
            )
            state = replace(state, current_card=updated_card)
            first_question = format_question_with_lead_in(
                updated_card.lead_in_text,
                updated_card.question_text,
            )

            if self._chunk_resolver is not None:
                cids = [
                    cid
                    for n in updated_card.nuggets
                    for cid in n.chunk_ids
                    if cid
                ]
                if cids:
                    resolved = await self._chunk_resolver(cids)
                    seen: set[str] = set()
                    ordered: list[Chunk] = []
                    for cid in cids:
                        if cid in resolved and cid not in seen:
                            seen.add(cid)
                            ordered.append(resolved[cid])
                    first_sources = tuple(ordered)

        out_of_kb = tuple(
            (sid, self._skill_names.get(sid, sid))
            for sid in state.out_of_kb_skill_ids
        )
        return InitSessionResult(
            state=state,
            first_question=first_question,
            out_of_kb_skills=out_of_kb,
            first_question_sources=first_sources,
        )

    async def conduct_turn(
        self,
        *,
        request_id: str,
        state: SessionState,
        answer_text: str,
    ) -> ConductTurnResult:
        """Run one turn with in-memory LRU idempotency keyed by request_id."""
        cached = self._idempotency.get(request_id)
        if cached is not None:
            return cached

        result = await conduct_turn(
            request_id=request_id,
            state=state,
            answer_text=answer_text,
            card_picker=self._card_picker,
            embedder=self._embedder,
            retriever=self._retriever,
            reranker=self._reranker,
            llm_client=self._llm_client,
            guard_client=self._guard_client,
            l1_model_id=self._l1_model_id,
            trace_repo=self._trace_repo,
            chunk_resolver=self._chunk_resolver,
            parent_chunk_resolver=self._parent_chunk_resolver,
            policy_config=self._policy_config,
            tau_off=self._tau_off,
            lead_in_threshold=self._lead_in_threshold,
            min_answer_tokens=self._min_answer_tokens,
            max_answer_tokens=self._max_answer_tokens,
            retrieve_top_k=self._retrieve_top_k,
            retrieval_mode=self._retrieval_mode,
            agent_max_tool_calls=self._agent_max_tool_calls,
            agent_timeout_seconds=self._agent_timeout_seconds,
        )
        self._idempotency.put(request_id, result)
        return result

    async def build_report(self, state: SessionState) -> BuildReportResult:
        """Build final session report, 3-view ReportRecord (1 LLM call), and hydrate ChunkRefs."""
        report, record, cost = await build_report_record(
            state,
            llm_client=self._llm_client,
            model_id=self._l1_model_id,
            config=self._policy_config,
            skill_names=self._skill_names,
        )
        if self._trace_repo is not None and (cost.prompt_tokens > 0 or cost.completion_tokens > 0):
            await self._trace_repo.record_llm_usage(
                model_id=cost.model_id or self._l1_model_id,
                cost=cost,
            )

        chunk_lookup: dict[str, Chunk] = {}
        if self._report_chunk_resolver is not None:
            all_cids: list[str] = []
            seen: set[str] = set()
            for sr in report.skill_reports:
                for cid in sr.study_chunk_ids:
                    if cid and cid not in seen:
                        seen.add(cid)
                        all_cids.append(cid)
            if all_cids:
                chunk_lookup = await self._report_chunk_resolver(all_cids)

        return BuildReportResult(
            report=report,
            chunk_lookup=chunk_lookup,
            skill_names=dict(self._skill_names),
            record=record,
        )
