"""Online turn orchestration: code guard -> retrieve+rerank -> G1 -> L1 (+off_topic) -> policy."""

from __future__ import annotations

import hashlib
import inspect
import logging
import re
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, cast

from opentelemetry import trace

from ai_service.application.session.agent_retrieval import (
    DEFAULT_AGENT_TIMEOUT_SECONDS,
    HARD_MAX_TOOL_CALLS,
    run_agent_retrieval_and_grade,
)
from ai_service.application.session.grade_context import (
    L1_PROMPT_VERSION,
    build_l1_grade_context,
    parse_answers_question,
    parse_declines,
    parse_l1_grades,
)
from ai_service.application.session.lead_in import (
    DEFAULT_LEAD_IN_THRESHOLD,
    format_question_with_lead_in,
    select_lead_in,
)
from ai_service.application.session.policy import apply_turn_policy
from ai_service.domain.errors import ExternalServiceError, ValidationError
from ai_service.domain.models import (
    CardKind,
    Chunk,
    GuardVerdict,
    ParentChunk,
    TurnCost,
    TurnTrace,
)
from ai_service.domain.policy import (
    ActiveCardState,
    CardPicker,
    CvPassage,
    NuggetEvidence,
    NuggetLabel,
    PolicyAction,
    PolicyConfig,
    SessionState,
)
from ai_service.domain.ports import (
    Embedder,
    GuardClient,
    LLMClient,
    Reranker,
    Retriever,
    ToolUseLLMClient,
    TraceRepository,
)

logger = logging.getLogger(__name__)
_tracer = trace.get_tracer("ai-service.session")

DEFAULT_MIN_ANSWER_TOKENS = 3
DEFAULT_MAX_ANSWER_TOKENS = 800
DEFAULT_MAX_UNBROKEN_TOKEN_CHARS = 200
_URL_PREFIX_RE = re.compile(r"^(?:https?://|ftp://|www\.)", re.IGNORECASE)
_SPACELESS_SCRIPT_RE = re.compile(
    r"[\u0e00-\u0e7f\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
)
DEFAULT_RETRIEVE_TOP_K = 20
DEFAULT_EVIDENCE_TOP_N = 3
# Reranker on-topic fast-pass threshold: a score >= DEFAULT_TAU_OFF is strong evidence the
# answer is on-topic, so L1 grades it unconditionally. A low score alone does NOT block
# (short multilingual/Vietnamese answers can score 0.0); instead L1 also returns
# `answers_question`, and OFF_TOPIC blocks only when reranker score < tau_off AND
# `answers_question` is false AND no nugget is covered/partial/contradicted.
DEFAULT_TAU_OFF = 0.05

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+|\r?\n+")
_MIN_SENTENCE_CHARS = 20
_MAX_SENTENCE_PIECES = 8
_SYNTH_CHUNK_PREFIXES = ("__card__:", "__card_q__:")

_APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u00b4": "'",
    }
)
_DECLINE_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;:!?\r\n]+|\b(?:and|but|because|since|therefore|nen|nhung)\b"
    r"|\bso\s+(?=(?:i|we|em|toi|minh|khong|ko|k)\b)"
)
_DECLINE_EDGE_PUNCT_RE = re.compile(r"^[\s\"'()\[\]\-–—]+|[\s\"'()\[\]\-–—]+$")
_DECLINE_WS_RE = re.compile(r"\s+")
# A decline is short. Longer text is never matched, which also bounds the pattern cost.
_MAX_DECLINE_CHARS = 300

_EN_FILLER_RE = re.compile(
    r"^(?:sorry|i'?m\s+sorry|i\s+am\s+sorry|my\s+apologies|apologies|"
    r"please|thank\s+you|thanks|honestly|frankly|actually|unfortunately|"
    r"to\s+be\s+honest|tbh|well|hmm+|um+|uh+)$"
)
_VI_FILLER_RE = re.compile(
    r"^(?:xin\s+loi|(?:em|toi|minh)\s+xin\s+loi|cam\s+on|(?:em|toi|minh)\s+cam\s+on|"
    r"da|vang|a|that\s+su|thuc\s+su|thu\s+that|noi\s+that|rat\s+tiec|"
    r"(?:em|toi|minh)\s+rat\s+tiec)$"
)

_EN_PREFIX = r"(?:(?:honestly|frankly|actually|unfortunately|sorry|well|tbh|to\s+be\s+honest)\s+)*"
_EN_OBJ = (
    r"(?:\s+(?:about|with|on|in|for|to|of))?"
    r"(?:\s+(?:this|that|it|these|those|this\s+topic|that\s+topic|this\s+question|"
    r"that\s+question|this\s+area|this\s+part|this\s+concept|this\s+technology|"
    r"this\s+tool|this\s+framework|this\s+one|the\s+answer|anything|much|at\s+all|"
    r"yet|before|previously|in\s+detail|in\s+depth|very\s+well|well|either|enough|"
    r"to\s+(?:this|that|the)(?:\s+question|\s+one)?|right\s+now|off\s+the\s+top\s+of\s+my\s+head|honestly|really))*"
)
_EN_POLITE_BEFORE = (
    r"(?:please\s+)?"
    r"(?:(?:can\s+we|could\s+we|may\s+we|let'?s|let\s+us|"
    r"(?:i|we)(?:'ll|\s+will|'d|\s+would)(?:\s+like\s+to)?)\s+)?"
    r"(?:please\s+)?"
)
_EN_POLITE_AFTER = r"(?:\s+please)?(?:\s+(?:thanks|thank\s+you))?"
_EN_NON_ANSWER_PATTERNS = (
    re.compile(
        rf"^{_EN_PREFIX}(?:(?:i|we)\s+)?(?:(?:really|honestly)\s+)?"
        rf"(?:do\s+not|don't|dont)\s+(?:really\s+)?"
        rf"(?:know|remember|recall|understand|"
        rf"have\s+(?:an?\s+answer|any\s+idea|much\s+idea|a\s+clue|(?:any\s+)?experience))"
        rf"{_EN_OBJ}{_EN_POLITE_AFTER}$"
    ),
    re.compile(
        rf"^{_EN_PREFIX}(?:(?:i(?:'m|\s+am)|we(?:'re|\s+are))\s+)?"
        rf"(?:not\s+(?:really\s+|very\s+|too\s+|so\s+|entirely\s+|quite\s+)?"
        rf"(?:sure|certain|familiar|confident|clear)|unsure|unfamiliar|clueless|"
        rf"drawing\s+a\s+blank){_EN_OBJ}{_EN_POLITE_AFTER}$"
    ),
    re.compile(
        rf"^{_EN_PREFIX}(?:(?:i|we)\s+have\s+)?(?:no\s+idea|no\s+clue|not\s+a\s+clue|idk|"
        rf"(?:no|little|zero|not\s+much)\s+(?:hands[- ]on\s+)?"
        rf"(?:experience|exposure|knowledge|background|answer)){_EN_OBJ}{_EN_POLITE_AFTER}$"
    ),
    re.compile(
        rf"^{_EN_PREFIX}(?:(?:i(?:'ve|\s+have)?|we(?:'ve|\s+have)?)\s+)?"
        rf"(?:never|not|haven't|have\s+not)\s+(?:really\s+)?"
        rf"(?:used|worked(?:\s+with|\s+on)?|done|tried|seen|heard(?:\s+of|\s+about)?|"
        rf"dealt(?:\s+with)?|touched|implemented|built|configured|encountered|"
        rf"studied|learned){_EN_OBJ}{_EN_POLITE_AFTER}$"
    ),
    re.compile(
        rf"^{_EN_PREFIX}(?:(?:i|we)\s+)?"
        rf"(?:can't|cannot|can\s+not|couldn't|could\s+not|(?:am|are)\s+unable\s+to|unable\s+to)\s+"
        rf"(?:really\s+)?(?:answer|explain|recall|remember|say|tell|help)"
        rf"{_EN_OBJ}{_EN_POLITE_AFTER}$"
    ),
    re.compile(
        rf"^{_EN_PREFIX}{_EN_POLITE_BEFORE}"
        rf"(?:skip|pass(?:\s+on)?){_EN_OBJ}{_EN_POLITE_AFTER}$"
    ),
    re.compile(
        rf"^{_EN_PREFIX}{_EN_POLITE_BEFORE}"
        rf"(?:move\s+on(?:\s+to\s+(?:the\s+)?(?:next\s+(?:question|one|topic)|"
        rf"another\s+(?:question|one|topic)))?|"
        rf"go\s+(?:on\s+)?to\s+(?:the\s+)?(?:next\s+(?:question|one|topic)|"
        rf"another\s+(?:question|one|topic))|"
        rf"(?:the\s+)?next\s+(?:question|one)){_EN_POLITE_AFTER}$"
    ),
)

_VI_PREFIX = (
    r"(?:(?:da|vang|a|that\s+su|thuc\s+su|xin\s+loi|hien\s+tai|thu\s+that|noi\s+that|"
    r"chac\s+la)\s+)*"
    r"(?:(?:em|toi|minh|ban\s+than\s+(?:em|toi|minh))\s+)?"
    r"(?:(?:cung|van|hien\s+tai|that\s+su|thuc\s+su)\s+)*"
)
_VI_OBJ = (
    r"(?:\s+(?:ve|voi|den|toi|cho))?"
    r"(?:\s+(?:cai\s+nay|dieu\s+nay|van\s+de\s+nay|phan\s+nay|cau\s+nay|cau\s+hoi\s+nay|"
    r"chu\s+de\s+nay|kien\s+thuc\s+nay|cong\s+nghe\s+nay|mang\s+nay|noi\s+dung\s+nay|"
    r"no|nay|do|day|gi|nhieu|ro|lam|qua|bao\s+gio|truoc\s+day|lan\s+nao|het|ca|dau|"
    r"giup\s+(?:em|toi|minh)|di|voi|a|nha|nhe|luon))*"
)
_VI_NON_ANSWER_PATTERNS = (
    re.compile(
        rf"^{_VI_PREFIX}(?:khong|ko|k|chua)\s+"
        rf"(?:biet|ro|chac|chac\s+chan|nho|hieu|nam\s+ro|nam\s+duoc|"
        rf"co\s+kinh\s+nghiem|co\s+kien\s+thuc|co\s+cau\s+tra\s+loi){_VI_OBJ}$"
    ),
    re.compile(
        rf"^{_VI_PREFIX}(?:khong|ko|k)\s+"
        rf"(?:tra\s+loi|giai\s+thich|nho|biet)\s+(?:duoc|noi){_VI_OBJ}$"
    ),
    re.compile(
        rf"^{_VI_PREFIX}(?:chua|khong|ko|k)\s+(?:tung\s+)?"
        rf"(?:lam|dung|su\s+dung|tiep\s+xuc|dung\s+den|dung\s+toi|cham\s+toi|"
        rf"hoc|tim\s+hieu|trien\s+khai|gap|trai\s+qua|lam\s+viec){_VI_OBJ}$"
    ),
    re.compile(rf"^{_VI_PREFIX}(?:cho\s+(?:em|toi|minh)\s+)?(?:bo\s+qua|pass|skip){_VI_OBJ}$"),
    re.compile(
        rf"^{_VI_PREFIX}(?:cho\s+(?:em|toi|minh)\s+)?"
        rf"(?:(?:chuyen(?:\s+sang)?|qua|sang)\s+"
        rf"(?:cau(?:\s+hoi)?\s+(?:khac|tiep\s+theo|sau)|phan\s+tiep\s+theo)|"
        rf"cau(?:\s+hoi)?\s+(?:tiep\s+theo|khac))"
        rf"(?:\s+(?:giup\s+(?:em|toi|minh)|cho\s+(?:em|toi|minh)|di|voi|nhe|nha|a|cam\s+on))*$"
    ),
)


def _normalize_for_decline_check(text: str) -> str:
    """Lowercase, normalize apostrophes, and strip diacritics (including Vietnamese đ)."""
    normalized = unicodedata.normalize("NFKC", text).translate(_APOSTROPHE_TRANSLATION)
    normalized = normalized.replace("đ", "d").replace("Đ", "d").casefold()
    decomposed = unicodedata.normalize("NFD", normalized)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return _DECLINE_WS_RE.sub(" ", stripped).strip()


def _is_decline_clause(clause: str) -> bool:
    return any(p.match(clause) for p in _EN_NON_ANSWER_PATTERNS) or any(
        p.match(clause) for p in _VI_NON_ANSWER_PATTERNS
    )


def _is_filler_clause(clause: str) -> bool:
    return bool(_EN_FILLER_RE.match(clause) or _VI_FILLER_RE.match(clause))


def is_honest_decline(answer_text: str) -> bool:
    """Return True if the entire answer is only a statement of not knowing/not having done it.

    Conservative: every non-empty sentence or clause must be either a non-answer
    (English or Vietnamese, with or without diacritics) or a short filler such as
    'sorry', and at least one clause must be a non-answer.
    """
    if len(answer_text) > _MAX_DECLINE_CHARS:
        return False
    normalized = _normalize_for_decline_check(answer_text)
    if not normalized:
        return False

    raw_clauses = _DECLINE_CLAUSE_SPLIT_RE.split(normalized)
    clauses = [
        _DECLINE_WS_RE.sub(" ", _DECLINE_EDGE_PUNCT_RE.sub("", c)).strip() for c in raw_clauses
    ]
    clauses = [c for c in clauses if c]
    if not clauses:
        return False

    has_non_answer = False
    for clause in clauses:
        if _is_decline_clause(clause):
            has_non_answer = True
        elif _is_filler_clause(clause):
            continue
        else:
            return False
    return has_non_answer


ChunkResolver = Callable[[Sequence[str]], Awaitable[dict[str, Chunk]]]
ParentChunkResolver = Callable[[Sequence[str]], Awaitable[list[ParentChunk]]]


class TurnGuardVerdict(StrEnum):
    """Turn-level guard verdict mapped to common_pb2.GuardVerdict."""

    PASS = "pass"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    OFF_TOPIC = "off_topic"
    INJECTION = "injection"


class RetrievalMode(StrEnum):
    """Online retrieval strategy: fixed workflow (default) or bounded A17 agent."""

    WORKFLOW = "workflow"
    AGENT = "agent"


@dataclass(frozen=True)
class TurnTraceSummaryData:
    """Non-PII telemetry summary returned to Interview-service."""

    trace_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    estimated_cost_usd: float = 0.0
    prompt_version: str = L1_PROMPT_VERSION
    step_latencies_ms: dict[str, int] = field(default_factory=dict)
    retrieval_mode: str = RetrievalMode.WORKFLOW.value
    llm_calls: int = 0
    tool_calls: int = 0


@dataclass(frozen=True)
class ConductTurnResult:
    """Outcome of ConductTurn ready for protobuf serialization."""

    state: SessionState
    guard_verdict: TurnGuardVerdict
    guard_message: str
    action: PolicyAction
    turn_evidences: tuple[NuggetEvidence, ...]
    next_question: str
    session_finished: bool
    trace: TurnTraceSummaryData
    retrieved_sources: tuple[Chunk, ...] = ()
    next_question_sources: tuple[Chunk, ...] = ()


def _is_url_token(token: str) -> bool:
    return bool(_URL_PREFIX_RE.match(token.lstrip("([<\"'")))


def _is_spaceless_script_token(token: str) -> bool:
    if not token:
        return False
    return len(_SPACELESS_SCRIPT_RE.findall(token)) / len(token) >= 0.3


def check_code_guard(
    answer_text: str,
    *,
    min_tokens: int = DEFAULT_MIN_ANSWER_TOKENS,
    max_tokens: int = DEFAULT_MAX_ANSWER_TOKENS,
    max_unbroken_chars: int = DEFAULT_MAX_UNBROKEN_TOKEN_CHARS,
) -> tuple[TurnGuardVerdict, str]:
    """Fast, zero-model length guard on whitespace-tokenized candidate answer."""
    tokens = answer_text.strip().split()
    for token in tokens:
        if (
            len(token) > max_unbroken_chars
            and not _is_url_token(token)
            and not _is_spaceless_script_token(token)
        ):
            return (
                TurnGuardVerdict.TOO_SHORT,
                "Your text could not be read as an answer because it has no spaces. "
                "Please write your response as normal words separated by spaces.",
            )
    count = len(tokens)
    if count < min_tokens:
        return (
            TurnGuardVerdict.TOO_SHORT,
            f"Your answer is too short ({count} words). Please elaborate on your reasoning.",
        )
    if count > max_tokens:
        return (
            TurnGuardVerdict.TOO_LONG,
            f"Your answer exceeds the maximum length ({count} > {max_tokens} words). "
            "Please summarize the key points.",
        )
    return TurnGuardVerdict.PASS, ""


def _sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _card_chunk_ids(card: ActiveCardState) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for nugget in card.nuggets:
        for cid in nugget.chunk_ids:
            if cid and cid not in seen:
                seen.add(cid)
                ordered.append(cid)
    return ordered


def _find_cv_passage(state: SessionState, passage_id: str) -> CvPassage | None:
    if not passage_id:
        return None
    for p in state.profile.cv_passages:
        if p.passage_id == passage_id:
            return p
    return None


def _split_answer_sentences(answer_text: str) -> list[str]:
    """Split answer into sentence pieces for off-topic fallback scoring."""
    raw_pieces = _SENTENCE_SPLIT_RE.split(answer_text.strip())
    pieces = [p.strip() for p in raw_pieces if len(p.strip()) >= _MIN_SENTENCE_CHARS]
    return pieces[:_MAX_SENTENCE_PIECES]


def _main_card_context_from_state(
    state: SessionState,
    active_card: ActiveCardState,
) -> tuple[str, list[str], list[str]]:
    """Extract (main_card_id, nugget_texts, chunk_ids) for a follow-up card from session state."""
    skill_state = state.skill_states.get(active_card.skill_id)
    if skill_state is None or not skill_state.evidences:
        return "", [], []

    main_card_id = ""
    if active_card.target_nugget_id:
        for ev in skill_state.evidences:
            if ev.nugget_id == active_card.target_nugget_id and ev.card_id != active_card.card_id:
                main_card_id = ev.card_id
                break
    if not main_card_id:
        for ev in reversed(skill_state.evidences):
            if ev.card_id and ev.card_id != active_card.card_id:
                main_card_id = ev.card_id
                break

    if not main_card_id:
        return "", [], []

    nugget_texts: list[str] = []
    seen_texts: set[str] = set()
    chunk_ids: list[str] = []
    seen_cids: set[str] = set()
    for ev in skill_state.evidences:
        if ev.card_id != main_card_id:
            continue
        text = ev.nugget_text.strip()
        if text and text not in seen_texts:
            seen_texts.add(text)
            nugget_texts.append(text)
        for cid in ev.chunk_ids:
            if cid and cid not in seen_cids:
                seen_cids.add(cid)
                chunk_ids.append(cid)
    return main_card_id, nugget_texts, chunk_ids


def _synthesize_card_chunks(card: ActiveCardState, resolved: dict[str, Chunk]) -> list[Chunk]:
    """Build card-side chunks for the single rerank call (KB chunks + synthesized card text)."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for cid in _card_chunk_ids(card):
        if cid in resolved and cid not in seen:
            seen.add(cid)
            chunks.append(resolved[cid])

    # Always include synthesized card text (question + nuggets) alongside resolved KB chunks
    # so short or multilingual answers matching the question directly are not flagged off-topic.
    synth_text = " ".join([card.question_text, *(n.text for n in card.nuggets)]).strip()
    synth_cid = f"__card__:{card.card_id}"
    if synth_text and synth_cid not in seen:
        seen.add(synth_cid)
        chunks.append(
            Chunk(
                chunk_id=synth_cid,
                document_id=card.card_id,
                parent_id=None,
                index_text=synth_text,
                heading_path=card.skill_id,
                skills=(card.skill_id,),
            )
        )

    # When the card has nuggets, also add a question-only chunk so short answers to follow-up
    # questions are not diluted by nugget text.
    question_text = card.question_text.strip()
    q_cid = f"__card_q__:{card.card_id}"
    if card.nuggets and question_text and question_text != synth_text and q_cid not in seen:
        seen.add(q_cid)
        chunks.append(
            Chunk(
                chunk_id=q_cid,
                document_id=card.card_id,
                parent_id=None,
                index_text=question_text,
                heading_path=card.skill_id,
                skills=(card.skill_id,),
            )
        )
    return chunks


async def conduct_turn(
    *,
    request_id: str,
    state: SessionState,
    answer_text: str,
    card_picker: CardPicker,
    embedder: Embedder,
    retriever: Retriever,
    reranker: Reranker,
    llm_client: LLMClient,
    guard_client: GuardClient,
    l1_model_id: str,
    trace_repo: TraceRepository | None = None,
    chunk_resolver: ChunkResolver | None = None,
    parent_chunk_resolver: ParentChunkResolver | None = None,
    policy_config: PolicyConfig | None = None,
    tau_off: float = DEFAULT_TAU_OFF,
    lead_in_threshold: float = DEFAULT_LEAD_IN_THRESHOLD,
    min_answer_tokens: int = DEFAULT_MIN_ANSWER_TOKENS,
    max_answer_tokens: int = DEFAULT_MAX_ANSWER_TOKENS,
    retrieve_top_k: int = DEFAULT_RETRIEVE_TOP_K,
    retrieval_mode: str = RetrievalMode.WORKFLOW,
    agent_max_tool_calls: int = HARD_MAX_TOOL_CALLS,
    agent_timeout_seconds: float = DEFAULT_AGENT_TIMEOUT_SECONDS,
) -> ConductTurnResult:
    """Execute one stateless online interview turn (Plan 005 Steps 3-9; A17 agent mode)."""
    if not request_id.strip():
        raise ValidationError("request_id must not be empty")
    try:
        mode = RetrievalMode(retrieval_mode.strip().lower())
    except ValueError as exc:
        raise ValidationError(
            f"Unsupported retrieval_mode {retrieval_mode!r}; expected 'workflow' or 'agent'"
        ) from exc

    turn_start = time.perf_counter()
    trace_id = uuid.uuid4().hex
    step_ms: dict[str, int] = {}
    answer_sha256 = _sha256_hex(answer_text)
    request_id_hash = _sha256_hex(request_id)

    if state.session_finished or state.current_card is None:
        finished = replace(
            state,
            current_card=None,
            session_finished=True,
            last_action=PolicyAction.END_SESSION,
        )
        total_ms = int((time.perf_counter() - turn_start) * 1000)
        summary = TurnTraceSummaryData(
            trace_id=trace_id,
            latency_ms=total_ms,
            step_latencies_ms=step_ms,
        )
        return ConductTurnResult(
            state=finished,
            guard_verdict=TurnGuardVerdict.PASS,
            guard_message="",
            action=PolicyAction.END_SESSION,
            turn_evidences=(),
            next_question="",
            session_finished=True,
            trace=summary,
        )

    active_card = state.current_card
    honest_decline = is_honest_decline(answer_text)

    # Step 3: Code guard (length check, zero model calls).
    with _tracer.start_as_current_span("turn.code_guard"):
        t0 = time.perf_counter()
        code_verdict, code_msg = check_code_guard(
            answer_text,
            min_tokens=min_answer_tokens,
            max_tokens=max_answer_tokens,
        )
        if code_verdict == TurnGuardVerdict.TOO_SHORT and honest_decline:
            code_verdict, code_msg = TurnGuardVerdict.PASS, ""
        step_ms["code_guard"] = int((time.perf_counter() - t0) * 1000)

    if code_verdict != TurnGuardVerdict.PASS:
        return await _finish_guard_blocked(
            trace_id=trace_id,
            request_id_hash=request_id_hash,
            session_id=state.session_id,
            answer_sha256=answer_sha256,
            state=state,
            card_picker=card_picker,
            guard_verdict=code_verdict,
            guard_message=code_msg,
            policy_config=policy_config,
            lead_in_threshold=lead_in_threshold,
            chunk_resolver=chunk_resolver,
            trace_repo=trace_repo,
            turn_start=turn_start,
            step_ms=step_ms,
            retrieved_sources=(),
            reranker=reranker,
        )

    # Steps 4 & 5: Run G1 guard and (embed -> hybrid retrieve -> single rerank) in parallel.
    async def _run_g1() -> tuple[GuardVerdict, str, TurnCost]:
        with _tracer.start_as_current_span("turn.guard_g1"):
            t0 = time.perf_counter()
            try:
                if hasattr(guard_client, "check_input_with_cost"):
                    verdict, reason, g1_cost = await cast(Any, guard_client).check_input_with_cost(
                        answer_text,
                        trace_id=trace_id,
                    )
                elif "trace_id" in inspect.signature(guard_client.check_input).parameters:
                    verdict, reason = await cast(Any, guard_client).check_input(
                        answer_text,
                        trace_id=trace_id,
                    )
                    g1_cost = TurnCost()
                else:
                    verdict, reason = await guard_client.check_input(answer_text)
                    g1_cost = TurnCost()
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(f"G1 guard failed: {exc}") from exc
            finally:
                step_ms["g1"] = int((time.perf_counter() - t0) * 1000)
            return verdict, reason, g1_cost

    async def _run_retrieval_and_rerank() -> tuple[bool, float, list[Chunk]]:
        # 1. Embed answer
        query_vector: list[float] | None = None
        with _tracer.start_as_current_span("turn.embed"):
            t0 = time.perf_counter()
            try:
                vectors = await embedder.embed_texts([answer_text])
                query_vector = vectors[0] if vectors else None
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(f"Embedder failed: {exc}") from exc
            finally:
                step_ms["embed"] = int((time.perf_counter() - t0) * 1000)

        # 2. Hybrid retrieve top-20 filtered by active card skill
        with _tracer.start_as_current_span("turn.retrieve"):
            t0 = time.perf_counter()
            try:
                retrieved = await _call_retriever_search(
                    retriever,
                    answer_text,
                    skill_ids=[active_card.skill_id],
                    top_k=retrieve_top_k,
                    query_vector=query_vector,
                )
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(f"Retriever failed: {exc}") from exc
            finally:
                step_ms["retrieve"] = int((time.perf_counter() - t0) * 1000)

        # Resolve card-side chunks
        card_cids = _card_chunk_ids(active_card)
        resolved_card_chunks: dict[str, Chunk] = {}
        if chunk_resolver is not None and card_cids:
            resolved_card_chunks = await chunk_resolver(card_cids)
        card_chunks = _synthesize_card_chunks(active_card, resolved_card_chunks)
        card_cid_set = {c.chunk_id for c in card_chunks}

        # Union (card_chunks U top_20), deduplicated by chunk_id
        combined: list[Chunk] = []
        seen_ids: set[str] = set()
        for chunk in (*card_chunks, *retrieved):
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                combined.append(chunk)

        if not combined:
            step_ms["rerank"] = 0
            return False, 0.0, []

        # 3. Single rerank call over (card_chunks U top_20)
        with _tracer.start_as_current_span("turn.rerank"):
            t0 = time.perf_counter()
            try:
                reranked = await reranker.rerank(
                    answer_text,
                    combined,
                    top_n=len(combined),
                )
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(f"Reranker failed: {exc}") from exc
            finally:
                step_ms["rerank"] = int((time.perf_counter() - t0) * 1000)

        card_scores = [c.score for c in reranked if c.chunk_id in card_cid_set]
        evidence = [c for c in reranked if c.chunk_id not in card_cid_set][:DEFAULT_EVIDENCE_TOP_N]
        best_score = max(card_scores) if card_scores else 0.0
        reranker_low_score = bool(card_scores) and best_score < tau_off

        if reranker_low_score:
            # Fallback (a): question as query, answer as the single text.
            question_query = active_card.question_text.strip()
            if question_query:
                answer_chunk = Chunk(
                    chunk_id=f"__answer__:{active_card.card_id}",
                    document_id=active_card.card_id,
                    parent_id=None,
                    index_text=answer_text,
                    heading_path=active_card.skill_id,
                    skills=(active_card.skill_id,),
                )
                with _tracer.start_as_current_span("turn.rerank_question_answer"):
                    t_extra = time.perf_counter()
                    try:
                        qa_reranked = await reranker.rerank(
                            question_query,
                            [answer_chunk],
                            top_n=1,
                        )
                        if qa_reranked:
                            best_score = max(best_score, max(c.score for c in qa_reranked))
                        if any(c.score >= tau_off for c in qa_reranked):
                            reranker_low_score = False
                    except ExternalServiceError:
                        raise
                    except Exception as exc:
                        raise ExternalServiceError(f"Reranker failed: {exc}") from exc
                    finally:
                        step_ms["rerank"] = step_ms.get("rerank", 0) + int(
                            (time.perf_counter() - t_extra) * 1000
                        )

        if reranker_low_score and active_card.kind in (CardKind.PROBE, CardKind.DIAGNOSE):
            # Fallback (b): for a follow-up card, score answer against the main card's context
            # (its nugget texts and their KB chunks) taken from session state.
            main_card_id, main_nugget_texts, main_cids = _main_card_context_from_state(
                state, active_card
            )
            main_chunks: list[Chunk] = []
            seen_main_cids: set[str] = set()
            if main_cids:
                missing_cids = [cid for cid in main_cids if cid not in resolved_card_chunks]
                extra_resolved: dict[str, Chunk] = {}
                if chunk_resolver is not None and missing_cids:
                    extra_resolved = await chunk_resolver(missing_cids)
                for cid in main_cids:
                    resolved_chunk = resolved_card_chunks.get(cid) or extra_resolved.get(cid)
                    if resolved_chunk is not None and resolved_chunk.chunk_id not in seen_main_cids:
                        seen_main_cids.add(resolved_chunk.chunk_id)
                        main_chunks.append(resolved_chunk)
            if main_nugget_texts:
                main_synth_cid = f"__main_card__:{main_card_id}"
                main_chunks.append(
                    Chunk(
                        chunk_id=main_synth_cid,
                        document_id=main_card_id,
                        parent_id=None,
                        index_text=" ".join(main_nugget_texts),
                        heading_path=active_card.skill_id,
                        skills=(active_card.skill_id,),
                    )
                )
            if main_chunks:
                with _tracer.start_as_current_span("turn.rerank_main_card"):
                    t_extra = time.perf_counter()
                    try:
                        main_reranked = await reranker.rerank(
                            answer_text,
                            main_chunks,
                            top_n=len(main_chunks),
                        )
                        if main_reranked:
                            best_score = max(best_score, max(c.score for c in main_reranked))
                        if any(c.score >= tau_off for c in main_reranked):
                            reranker_low_score = False
                    except ExternalServiceError:
                        raise
                    except Exception as exc:
                        raise ExternalServiceError(f"Reranker failed: {exc}") from exc
                    finally:
                        step_ms["rerank"] = step_ms.get("rerank", 0) + int(
                            (time.perf_counter() - t_extra) * 1000
                        )

        if reranker_low_score:
            # Fallback (c): existing sentence-level check.
            synth_chunks = [c for c in card_chunks if c.chunk_id.startswith(_SYNTH_CHUNK_PREFIXES)]
            pieces = _split_answer_sentences(answer_text)
            if synth_chunks and len(pieces) >= 2:
                with _tracer.start_as_current_span("turn.rerank_sentences"):
                    t_extra = time.perf_counter()
                    try:
                        for piece in pieces:
                            piece_reranked = await reranker.rerank(
                                piece,
                                synth_chunks,
                                top_n=len(synth_chunks),
                            )
                            if piece_reranked:
                                best_score = max(best_score, max(c.score for c in piece_reranked))
                            if any(c.score >= tau_off for c in piece_reranked):
                                reranker_low_score = False
                                break
                    except ExternalServiceError:
                        raise
                    except Exception as exc:
                        raise ExternalServiceError(f"Reranker failed: {exc}") from exc
                    finally:
                        step_ms["rerank"] = step_ms.get("rerank", 0) + int(
                            (time.perf_counter() - t_extra) * 1000
                        )

        if reranker_low_score and honest_decline:
            reranker_low_score = False

        return reranker_low_score, best_score, evidence

    reranker_low_score, best_rerank_score, evidence_chunks = await _run_retrieval_and_rerank()

    if honest_decline:
        g1_verdict, g1_reason, g1_cost = GuardVerdict.ALLOW, "honest_decline", TurnCost()
        step_ms["g1"] = 0
    else:
        g1_verdict, g1_reason, g1_cost = await _run_g1()

    if g1_verdict == GuardVerdict.BLOCK:
        msg = (
            "Your response was flagged by our safety filter. "
            "Please answer the interview question directly."
        )
        if g1_reason:
            msg = f"{msg} ({g1_reason})"
        return await _finish_guard_blocked(
            trace_id=trace_id,
            request_id_hash=request_id_hash,
            session_id=state.session_id,
            answer_sha256=answer_sha256,
            state=state,
            card_picker=card_picker,
            guard_verdict=TurnGuardVerdict.INJECTION,
            guard_message=msg,
            policy_config=policy_config,
            lead_in_threshold=lead_in_threshold,
            chunk_resolver=chunk_resolver,
            trace_repo=trace_repo,
            turn_start=turn_start,
            step_ms=step_ms,
            retrieved_sources=tuple(evidence_chunks),
            reranker=reranker,
            cost=g1_cost,
            model_id=g1_cost.model_id,
        )

    # Step 6: L1 grading — fixed workflow (default) or A17 bounded agent retrieval.
    payload: dict[str, Any]
    llm_cost: TurnCost
    prompt_version: str
    llm_calls: int
    tool_calls: int

    if mode == RetrievalMode.AGENT:
        if not hasattr(llm_client, "converse_with_tools"):
            raise ValidationError(
                "llm_client does not implement converse_with_tools required for A17 agent mode"
            )
        t0 = time.perf_counter()
        try:
            agent_res = await run_agent_retrieval_and_grade(
                active_card=active_card,
                answer_text=answer_text,
                cv_passages=state.profile.cv_passages,
                embedder=embedder,
                retriever=retriever,
                reranker=reranker,
                llm_client=cast(ToolUseLLMClient, llm_client),
                model_id=l1_model_id,
                max_tool_calls=agent_max_tool_calls,
                timeout_seconds=agent_timeout_seconds,
                retrieve_top_k=retrieve_top_k,
                trace_id=trace_id,
                initial_evidence_chunks=evidence_chunks,
            )
        finally:
            step_ms["l1"] = int((time.perf_counter() - t0) * 1000)

        payload = agent_res.payload
        llm_cost = agent_res.cost
        prompt_version = agent_res.prompt_version
        evidence_chunks = list(agent_res.evidence_chunks)
        llm_calls = agent_res.llm_calls
        tool_calls = agent_res.tool_calls
    else:
        parent_chunks: list[ParentChunk] = []
        if parent_chunk_resolver is not None:
            parent_ids = [c.parent_id for c in evidence_chunks if c.parent_id]
            if parent_ids:
                parent_chunks = await parent_chunk_resolver(parent_ids)

        cv_passage = _find_cv_passage(state, active_card.cv_passage_id)
        prompt = build_l1_grade_context(
            question_text=active_card.question_text,
            answer_text=answer_text,
            nuggets=active_card.nuggets,
            parent_chunks=parent_chunks,
            evidence_chunks=evidence_chunks,
            cv_passage=cv_passage,
        )

        with _tracer.start_as_current_span("turn.grade_l1") as span:
            span.set_attribute("ai.prompt_version", prompt.prompt_version)
            span.set_attribute("ai.model_id", l1_model_id)
            span.set_attribute("ai.retrieval_mode", mode.value)
            t0 = time.perf_counter()
            try:
                if "trace_id" in inspect.signature(llm_client.generate_json).parameters:
                    payload, llm_cost = await llm_client.generate_json(
                        system_prompt=prompt.system_prompt,
                        user_prompt=prompt.user_prompt,
                        model_id=l1_model_id,
                        max_tokens=1024,
                        trace_id=trace_id,
                    )
                else:
                    payload, llm_cost = await llm_client.generate_json(
                        system_prompt=prompt.system_prompt,
                        user_prompt=prompt.user_prompt,
                        model_id=l1_model_id,
                        max_tokens=1024,
                    )
            except ExternalServiceError:
                raise
            except Exception as exc:
                raise ExternalServiceError(f"L1 grader failed: {exc}") from exc
            finally:
                step_ms["l1"] = int((time.perf_counter() - t0) * 1000)

        prompt_version = prompt.prompt_version
        llm_calls = 1
        tool_calls = 0

    if g1_cost.estimated_cost_usd > 0.0:
        llm_cost = replace(
            llm_cost,
            estimated_cost_usd=llm_cost.estimated_cost_usd + g1_cost.estimated_cost_usd,
        )

    grades = parse_l1_grades(payload, active_card.nuggets, answer_text=answer_text)

    # Post-L1 off-topic gate: only consulted when reranker score was low (and not an honest
    # decline). Block as OFF_TOPIC only when L1 reports `answers_question == False` AND
    # `declines == False` AND no nugget was graded covered, partial, or contradicted.
    if reranker_low_score:
        answers_question = parse_answers_question(payload)
        declines = parse_declines(payload)
        has_substantive_nugget = any(
            g.label in (NuggetLabel.COVERED, NuggetLabel.PARTIAL, NuggetLabel.CONTRADICTED)
            for g in grades
        )
        block_off_topic = (not answers_question) and (not declines) and (not has_substantive_nugget)
        logger.info(
            "Low-score turn off-topic gate: score=%.4f answers_question=%s declines=%s decision=%s",
            best_rerank_score,
            answers_question,
            declines,
            "off_topic" if block_off_topic else "grade",
        )
        if block_off_topic:
            return await _finish_guard_blocked(
                trace_id=trace_id,
                request_id_hash=request_id_hash,
                session_id=state.session_id,
                answer_sha256=answer_sha256,
                state=state,
                card_picker=card_picker,
                guard_verdict=TurnGuardVerdict.OFF_TOPIC,
                guard_message=(
                    "Your answer appears off-topic for the current question. "
                    "Please focus on the technical topic being asked."
                ),
                policy_config=policy_config,
                lead_in_threshold=lead_in_threshold,
                chunk_resolver=chunk_resolver,
                trace_repo=trace_repo,
                turn_start=turn_start,
                step_ms=step_ms,
                retrieved_sources=tuple(evidence_chunks),
                reranker=reranker,
                cost=llm_cost,
                model_id=llm_cost.model_id or l1_model_id,
                prompt_version=prompt_version,
                retrieval_mode=mode.value,
                llm_calls=llm_calls,
                tool_calls=tool_calls,
            )

    # Step 7: Policy transition + lead-in for next card.
    with _tracer.start_as_current_span("turn.policy"):
        t0 = time.perf_counter()
        policy_res = await apply_turn_policy(
            state=state,
            card_picker=card_picker,
            grades=grades,
            guard_blocked=False,
            config=policy_config,
            reranker=reranker,
            step_ms=step_ms,
        )
        step_ms["policy"] = int((time.perf_counter() - t0) * 1000)

    next_state = policy_res.state
    next_question = ""
    next_sources: tuple[Chunk, ...] = ()

    if not next_state.session_finished and next_state.current_card is not None:
        with _tracer.start_as_current_span("turn.lead_in"):
            t0 = time.perf_counter()
            card_emb = policy_res.next_card.embedding if policy_res.next_card else None
            lead = select_lead_in(
                card_emb,
                next_state.profile.cv_passages,
                threshold=lead_in_threshold,
            )
            updated_card = replace(
                next_state.current_card,
                lead_in_text=lead.lead_in_text,
                cv_passage_id=lead.cv_passage_id,
            )
            next_state = replace(next_state, current_card=updated_card)
            next_question = format_question_with_lead_in(
                updated_card.lead_in_text,
                updated_card.question_text,
            )
            step_ms["lead_in"] = int((time.perf_counter() - t0) * 1000)

        next_sources = await _resolve_card_sources(updated_card, chunk_resolver)

    total_ms = int((time.perf_counter() - turn_start) * 1000)
    await _record_trace(
        trace_repo=trace_repo,
        trace_id=trace_id,
        request_id_hash=request_id_hash,
        session_id=state.session_id,
        answer_sha256=answer_sha256,
        guard_verdict=GuardVerdict.ALLOW,
        cost=llm_cost,
        total_ms=total_ms,
        model_id=llm_cost.model_id or l1_model_id,
    )

    summary = TurnTraceSummaryData(
        trace_id=trace_id,
        prompt_tokens=llm_cost.prompt_tokens,
        completion_tokens=llm_cost.completion_tokens,
        latency_ms=total_ms,
        estimated_cost_usd=llm_cost.estimated_cost_usd,
        prompt_version=prompt_version,
        step_latencies_ms=step_ms,
        retrieval_mode=mode.value,
        llm_calls=llm_calls,
        tool_calls=tool_calls,
    )
    return ConductTurnResult(
        state=next_state,
        guard_verdict=TurnGuardVerdict.PASS,
        guard_message="",
        action=policy_res.action,
        turn_evidences=policy_res.turn_evidences,
        next_question=next_question,
        session_finished=next_state.session_finished,
        trace=summary,
        retrieved_sources=tuple(evidence_chunks),
        next_question_sources=next_sources,
    )


async def _finish_guard_blocked(
    *,
    trace_id: str,
    request_id_hash: str,
    session_id: str,
    answer_sha256: str,
    state: SessionState,
    card_picker: CardPicker,
    guard_verdict: TurnGuardVerdict,
    guard_message: str,
    policy_config: PolicyConfig | None,
    lead_in_threshold: float,
    chunk_resolver: ChunkResolver | None,
    trace_repo: TraceRepository | None,
    turn_start: float,
    step_ms: dict[str, int],
    retrieved_sources: tuple[Chunk, ...],
    reranker: Reranker | None = None,
    cost: TurnCost | None = None,
    model_id: str = "",
    prompt_version: str = L1_PROMPT_VERSION,
    retrieval_mode: str = RetrievalMode.WORKFLOW.value,
    llm_calls: int = 0,
    tool_calls: int = 0,
) -> ConductTurnResult:
    with _tracer.start_as_current_span("turn.policy"):
        t0 = time.perf_counter()
        policy_res = await apply_turn_policy(
            state=state,
            card_picker=card_picker,
            guard_blocked=True,
            config=policy_config,
            reranker=reranker,
            step_ms=step_ms,
        )
        step_ms["policy"] = int((time.perf_counter() - t0) * 1000)

    next_state = policy_res.state
    next_question = ""
    next_sources: tuple[Chunk, ...] = ()

    if not next_state.session_finished and next_state.current_card is not None:
        if policy_res.action != PolicyAction.REPEAT and policy_res.next_card is not None:
            lead = select_lead_in(
                policy_res.next_card.embedding,
                next_state.profile.cv_passages,
                threshold=lead_in_threshold,
            )
            updated_card = replace(
                next_state.current_card,
                lead_in_text=lead.lead_in_text,
                cv_passage_id=lead.cv_passage_id,
            )
            next_state = replace(next_state, current_card=updated_card)

        assert next_state.current_card is not None
        next_question = format_question_with_lead_in(
            next_state.current_card.lead_in_text,
            next_state.current_card.question_text,
        )
        next_sources = await _resolve_card_sources(next_state.current_card, chunk_resolver)

    effective_cost = cost if cost is not None else TurnCost()
    total_ms = int((time.perf_counter() - turn_start) * 1000)
    await _record_trace(
        trace_repo=trace_repo,
        trace_id=trace_id,
        request_id_hash=request_id_hash,
        session_id=session_id,
        answer_sha256=answer_sha256,
        guard_verdict=GuardVerdict.BLOCK,
        cost=effective_cost,
        total_ms=total_ms,
        model_id=model_id,
    )

    summary = TurnTraceSummaryData(
        trace_id=trace_id,
        prompt_tokens=effective_cost.prompt_tokens,
        completion_tokens=effective_cost.completion_tokens,
        latency_ms=total_ms,
        estimated_cost_usd=effective_cost.estimated_cost_usd,
        prompt_version=prompt_version,
        step_latencies_ms=step_ms,
        retrieval_mode=retrieval_mode,
        llm_calls=llm_calls,
        tool_calls=tool_calls,
    )
    return ConductTurnResult(
        state=next_state,
        guard_verdict=guard_verdict,
        guard_message=guard_message,
        action=policy_res.action,
        turn_evidences=policy_res.turn_evidences,
        next_question=next_question,
        session_finished=next_state.session_finished,
        trace=summary,
        retrieved_sources=retrieved_sources,
        next_question_sources=next_sources,
    )


async def _resolve_card_sources(
    card: ActiveCardState,
    chunk_resolver: ChunkResolver | None,
) -> tuple[Chunk, ...]:
    cids = _card_chunk_ids(card)
    if not cids or chunk_resolver is None:
        return ()
    resolved = await chunk_resolver(cids)
    return tuple(resolved[cid] for cid in cids if cid in resolved)


async def _call_retriever_search(
    retriever: Retriever,
    query: str,
    *,
    skill_ids: list[str] | None,
    top_k: int,
    query_vector: list[float] | None,
) -> list[Chunk]:
    """Call `retriever.search` passing `query_vector` when supported by the implementation."""
    params = inspect.signature(retriever.search).parameters
    accepts_qv = "query_vector" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_qv:
        return await retriever.search(
            query,
            skill_ids=skill_ids,
            top_k=top_k,
            query_vector=query_vector,
        )
    return await retriever.search(
        query,
        skill_ids=skill_ids,
        top_k=top_k,
    )


async def _record_trace(
    *,
    trace_repo: TraceRepository | None,
    trace_id: str,
    request_id_hash: str,
    session_id: str,
    answer_sha256: str,
    guard_verdict: GuardVerdict,
    cost: TurnCost,
    total_ms: int,
    model_id: str,
) -> None:
    if trace_repo is None:
        return
    with _tracer.start_as_current_span("turn.trace_record"):
        try:
            await trace_repo.record_turn_trace(
                TurnTrace(
                    trace_id=trace_id,
                    request_id=request_id_hash,
                    session_id=session_id,
                    answer_sha256=answer_sha256,
                    guard_verdict=guard_verdict,
                    prompt_tokens=cost.prompt_tokens,
                    completion_tokens=cost.completion_tokens,
                    estimated_cost_usd=cost.estimated_cost_usd,
                    latency_ms=total_ms,
                    model_id=model_id,
                )
            )
        except Exception:
            logger.warning(
                "Failed to record turn trace (trace_id=%s, session_id=%s)",
                trace_id,
                session_id,
                exc_info=True,
            )
