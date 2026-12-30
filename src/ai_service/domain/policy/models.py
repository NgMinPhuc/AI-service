"""Pure-stdlib domain policy models (Beta tracking, session state, report data)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ai_service.domain.models import CardKind, NuggetImportance


class SkillLevel(StrEnum):
    UNSPECIFIED = "unspecified"
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"


class NuggetLabel(StrEnum):
    """Per-nugget grading label used by the interview policy."""

    COVERED = "covered"
    PARTIAL = "partial"
    MISSING = "missing"
    CONTRADICTED = "contradicted"
    OUT_OF_EVIDENCE = "out_of_evidence"


class PolicyAction(StrEnum):
    UNSPECIFIED = "unspecified"
    ADVANCE = "advance"
    PROBE = "probe"
    DIAGNOSE = "diagnose"
    SWITCH_SKILL = "switch_skill"
    REPEAT = "repeat"
    END_SESSION = "end_session"


class CvPassageType(StrEnum):
    UNSPECIFIED = "unspecified"
    PROJECT = "project"
    EXPERIENCE = "experience"
    SUMMARY = "summary"
    EDUCATION = "education"
    OTHER = "other"


@dataclass(frozen=True)
class BetaParams:
    """Beta(alpha, beta) posterior parameters for a skill."""

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.alpha <= 0.0 or self.beta <= 0.0:
            raise ValueError(f"Beta parameters must be > 0, got ({self.alpha}, {self.beta})")

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        total = self.alpha + self.beta
        return (self.alpha * self.beta) / (total * total * (total + 1.0))


@dataclass(frozen=True)
class CardNuggetSnapshot:
    """Immutable snapshot of a card nugget stored inside SessionState."""

    nugget_id: str
    text: str
    importance: NuggetImportance = NuggetImportance.CORE
    chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActiveCardState:
    """Snapshot of the currently active interview card."""

    card_id: str
    skill_id: str
    kind: CardKind
    difficulty: int
    question_text: str
    lead_in_text: str = ""
    cv_passage_id: str = ""
    nuggets: tuple[CardNuggetSnapshot, ...] = ()
    target_nugget_id: str = ""


@dataclass(frozen=True)
class NuggetGrade:
    """L1 grading output for a single rubric nugget on a turn."""

    nugget_id: str
    label: NuggetLabel
    quote: str = ""
    out_of_evidence_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class NuggetEvidence:
    """Recorded evidence for a nugget in a skill's history."""

    skill_id: str
    nugget_id: str
    nugget_text: str
    importance: NuggetImportance
    label: NuggetLabel
    quote: str = ""
    card_id: str = ""
    chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillState:
    """Per-skill interview state."""

    skill_id: str
    beta: BetaParams
    turns_asked: int = 0
    current_difficulty: int = 1
    seen_chunk_ids: tuple[str, ...] = ()
    evidences: tuple[NuggetEvidence, ...] = ()
    study_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class JdSkill:
    skill_id: str
    required_level: SkillLevel = SkillLevel.MID
    weight: float = 1.0


@dataclass(frozen=True)
class CvPassage:
    passage_id: str
    passage_type: CvPassageType = CvPassageType.OTHER
    text: str = ""
    embedding: tuple[float, ...] = ()


@dataclass(frozen=True)
class CandidateProfile:
    cv_id: str
    jd_id: str
    target_level: SkillLevel = SkillLevel.MID
    cv_skill_ids: tuple[str, ...] = ()
    jd_skills: tuple[JdSkill, ...] = ()
    gap_skill_ids: tuple[str, ...] = ()
    cv_passages: tuple[CvPassage, ...] = ()
    jd_title: str = ""
    jd_text: str = ""  # read once at session start, never kept in the state


@dataclass(frozen=True)
class SessionState:
    """Serializable domain representation of an interview session."""

    schema_version: int
    session_id: str
    profile: CandidateProfile
    skill_queue: tuple[str, ...] = ()
    current_skill_index: int = 0
    out_of_kb_skill_ids: tuple[str, ...] = ()
    skill_states: dict[str, SkillState] = None  # type: ignore[assignment]
    current_card: ActiveCardState | None = None
    total_turns: int = 0
    max_turns: int = 15
    consecutive_guard_blocks: int = 0
    asked_card_ids: tuple[str, ...] = ()
    prior_asked_card_ids: tuple[str, ...] = ()
    # planned_card_ids[i] is the opening card of skill_queue[i]; may be shorter than the queue.
    planned_card_ids: tuple[str, ...] = ()
    session_finished: bool = False
    last_action: PolicyAction = PolicyAction.UNSPECIFIED

    def __post_init__(self) -> None:
        if self.skill_states is None:
            object.__setattr__(self, "skill_states", {})

    @property
    def current_skill_id(self) -> str | None:
        if 0 <= self.current_skill_index < len(self.skill_queue):
            return self.skill_queue[self.current_skill_index]
        return None


@dataclass(frozen=True)
class SkillScore:
    mean: float
    ci_lower: float
    ci_upper: float
    alpha: float
    beta: float


@dataclass(frozen=True)
class SkillReportData:
    skill_id: str
    skill_name: str
    score: SkillScore
    nuggets: tuple[NuggetEvidence, ...]
    study_chunk_ids: tuple[str, ...]
    turns_asked: int


@dataclass(frozen=True)
class SessionReportData:
    session_id: str
    overall_score: float
    skill_reports: tuple[SkillReportData, ...]
    out_of_kb_skill_ids: tuple[str, ...]
    total_turns: int
