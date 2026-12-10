"""Domain models and enums (pure stdlib only)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class Role(StrEnum):
    CANDIDATE = "CANDIDATE"
    ADMIN = "ADMIN"
    SERVICE = "SERVICE"


@dataclass(frozen=True)
class AuthContext:
    user_id: str
    roles: frozenset[Role]
    raw_token: str = ""

    @property
    def is_admin(self) -> bool:
        return Role.ADMIN in self.roles

    @property
    def is_service(self) -> bool:
        return Role.SERVICE in self.roles

    @property
    def is_privileged(self) -> bool:
        return self.is_admin or self.is_service


class CardKind(StrEnum):
    MAIN = "main"
    PROBE = "probe"
    DIAGNOSE = "diagnose"


class NuggetImportance(StrEnum):
    CORE = "core"
    DETAIL = "detail"


class L1Label(StrEnum):
    """L1 online grading label per rubric nugget."""

    COVERED = "covered"
    PARTIAL = "partial"
    MISSING = "missing"
    CONTRADICTED = "contradicted"
    OUT_OF_EVIDENCE = "out_of_evidence"


class L3Verdict(StrEnum):
    """L3 offline verification verdict for generated card nuggets."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient"


class GuardVerdict(StrEnum):
    """Input/output safety guard verdict."""

    ALLOW = "allow"
    WARN = "warn"
    BLOCK = "block"


class BuildJobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class BuildJobType(StrEnum):
    INGEST = "ingest"
    CARD_BANK = "card_bank"


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    source_url: str
    license: str
    attribution: str
    content_hash: str
    hint_skill_ids: tuple[str, ...] = ()
    created_at: datetime | None = None


@dataclass(frozen=True)
class ParentChunk:
    parent_id: str
    document_id: str
    heading_path: str
    text: str
    token_count: int = 0


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    parent_id: str | None
    index_text: str
    heading_path: str
    skills: tuple[str, ...] = ()
    tier: int = 1
    split: str = "train"
    license: str = ""
    attribution: str = ""
    embedding: tuple[float, ...] | None = None
    score: float = 0.0


@dataclass(frozen=True)
class Nugget:
    nugget_id: str
    card_id: str
    text: str
    importance: NuggetImportance = NuggetImportance.CORE
    chunk_ids: tuple[str, ...] = ()
    verified: bool = False
    verdict: L3Verdict | None = None


@dataclass(frozen=True)
class Card:
    card_id: str
    skill_ids: tuple[str, ...]
    kind: CardKind
    question_text: str
    difficulty: int
    parent_card_id: str | None = None
    nuggets: tuple[Nugget, ...] = ()
    embedding: tuple[float, ...] | None = None
    rejected_at: datetime | None = None
    rejected_reason: str | None = None
    created_at: datetime | None = None

    @property
    def is_rejected(self) -> bool:
        return self.rejected_at is not None


@dataclass(frozen=True)
class TurnCost:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: int = 0
    model_id: str = ""


@dataclass(frozen=True)
class ToolUseLoopResult:
    """Outcome of a bounded multi-step tool-use LLM loop (A17 online agent variant)."""

    payload: dict[str, object]
    cost: TurnCost
    llm_calls: int = 1
    tool_calls: int = 0
    tool_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnTrace:
    """Non-PII telemetry record for a single interview turn (no user text stored)."""

    trace_id: str
    request_id: str
    session_id: str
    answer_sha256: str
    guard_verdict: GuardVerdict
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    latency_ms: int
    model_id: str = ""
    created_at: datetime | None = None


@dataclass(frozen=True)
class BuildJob:
    job_id: str
    job_type: BuildJobType
    status: BuildJobStatus
    total_items: int = 0
    processed_items: int = 0
    failed_items: int = 0
    cards_created: int = 0
    cards_verified: int = 0
    estimated_cost_usd: float = 0.0
    error_message: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None


@dataclass(frozen=True)
class BuildJobItem:
    item_id: str
    job_id: str
    target_key: str
    status: BuildJobStatus
    error_message: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


DEFAULT_REPORT_DISCLAIMER = (
    "AI-generated interview scores and summaries are for practice only "
    "and must not be used as a hiring decision."
)


@dataclass(frozen=True)
class ReportRecord:
    """Structured report record filtered into User, Admin, and Recruiter views (ADR-0007)."""

    session_id: str
    overall_score: float
    jd_fit_score: float
    total_turns: int
    out_of_kb_skill_ids: tuple[str, ...] = ()
    strengths: tuple[str, ...] = ()
    cv_contradictions: tuple[str, ...] = ()
    user_advice: str = ""
    recruiter_summary: str = ""
    admin_notes: str = ""
    disclaimer: str = DEFAULT_REPORT_DISCLAIMER
    trace: tuple[str, ...] = ()
