from ai import session_state_pb2 as _session_state_pb2
from common import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class InitSessionRequest(_message.Message):
    __slots__ = ("session_id", "profile", "previously_asked_card_ids", "max_turns")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PROFILE_FIELD_NUMBER: _ClassVar[int]
    PREVIOUSLY_ASKED_CARD_IDS_FIELD_NUMBER: _ClassVar[int]
    MAX_TURNS_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    profile: _common_pb2.CandidateProfile
    previously_asked_card_ids: _containers.RepeatedScalarFieldContainer[str]
    max_turns: int
    def __init__(self, session_id: _Optional[str] = ..., profile: _Optional[_Union[_common_pb2.CandidateProfile, _Mapping]] = ..., previously_asked_card_ids: _Optional[_Iterable[str]] = ..., max_turns: _Optional[int] = ...) -> None: ...

class InitSessionResponse(_message.Message):
    __slots__ = ("state", "first_question", "first_card", "out_of_kb_skills", "first_question_sources")
    STATE_FIELD_NUMBER: _ClassVar[int]
    FIRST_QUESTION_FIELD_NUMBER: _ClassVar[int]
    FIRST_CARD_FIELD_NUMBER: _ClassVar[int]
    OUT_OF_KB_SKILLS_FIELD_NUMBER: _ClassVar[int]
    FIRST_QUESTION_SOURCES_FIELD_NUMBER: _ClassVar[int]
    state: _session_state_pb2.SessionState
    first_question: str
    first_card: _session_state_pb2.ActiveCardState
    out_of_kb_skills: _containers.RepeatedCompositeFieldContainer[_common_pb2.SkillRef]
    first_question_sources: _containers.RepeatedCompositeFieldContainer[_common_pb2.ChunkRef]
    def __init__(self, state: _Optional[_Union[_session_state_pb2.SessionState, _Mapping]] = ..., first_question: _Optional[str] = ..., first_card: _Optional[_Union[_session_state_pb2.ActiveCardState, _Mapping]] = ..., out_of_kb_skills: _Optional[_Iterable[_Union[_common_pb2.SkillRef, _Mapping]]] = ..., first_question_sources: _Optional[_Iterable[_Union[_common_pb2.ChunkRef, _Mapping]]] = ...) -> None: ...

class ConductTurnRequest(_message.Message):
    __slots__ = ("request_id", "state", "answer_text")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    STATE_FIELD_NUMBER: _ClassVar[int]
    ANSWER_TEXT_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    state: _session_state_pb2.SessionState
    answer_text: str
    def __init__(self, request_id: _Optional[str] = ..., state: _Optional[_Union[_session_state_pb2.SessionState, _Mapping]] = ..., answer_text: _Optional[str] = ...) -> None: ...

class TurnTraceSummary(_message.Message):
    __slots__ = ("trace_id", "prompt_tokens", "completion_tokens", "latency_ms", "estimated_cost_usd")
    TRACE_ID_FIELD_NUMBER: _ClassVar[int]
    PROMPT_TOKENS_FIELD_NUMBER: _ClassVar[int]
    COMPLETION_TOKENS_FIELD_NUMBER: _ClassVar[int]
    LATENCY_MS_FIELD_NUMBER: _ClassVar[int]
    ESTIMATED_COST_USD_FIELD_NUMBER: _ClassVar[int]
    trace_id: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    estimated_cost_usd: float
    def __init__(self, trace_id: _Optional[str] = ..., prompt_tokens: _Optional[int] = ..., completion_tokens: _Optional[int] = ..., latency_ms: _Optional[int] = ..., estimated_cost_usd: _Optional[float] = ...) -> None: ...

class ConductTurnResponse(_message.Message):
    __slots__ = ("state", "guard_verdict", "guard_message", "action", "turn_evidences", "next_question", "next_card", "session_finished", "trace", "retrieved_sources", "next_question_sources")
    STATE_FIELD_NUMBER: _ClassVar[int]
    GUARD_VERDICT_FIELD_NUMBER: _ClassVar[int]
    GUARD_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    ACTION_FIELD_NUMBER: _ClassVar[int]
    TURN_EVIDENCES_FIELD_NUMBER: _ClassVar[int]
    NEXT_QUESTION_FIELD_NUMBER: _ClassVar[int]
    NEXT_CARD_FIELD_NUMBER: _ClassVar[int]
    SESSION_FINISHED_FIELD_NUMBER: _ClassVar[int]
    TRACE_FIELD_NUMBER: _ClassVar[int]
    RETRIEVED_SOURCES_FIELD_NUMBER: _ClassVar[int]
    NEXT_QUESTION_SOURCES_FIELD_NUMBER: _ClassVar[int]
    state: _session_state_pb2.SessionState
    guard_verdict: _common_pb2.GuardVerdict
    guard_message: str
    action: _common_pb2.PolicyAction
    turn_evidences: _containers.RepeatedCompositeFieldContainer[_common_pb2.NuggetEvidence]
    next_question: str
    next_card: _session_state_pb2.ActiveCardState
    session_finished: bool
    trace: TurnTraceSummary
    retrieved_sources: _containers.RepeatedCompositeFieldContainer[_common_pb2.ChunkRef]
    next_question_sources: _containers.RepeatedCompositeFieldContainer[_common_pb2.ChunkRef]
    def __init__(self, state: _Optional[_Union[_session_state_pb2.SessionState, _Mapping]] = ..., guard_verdict: _Optional[_Union[_common_pb2.GuardVerdict, str]] = ..., guard_message: _Optional[str] = ..., action: _Optional[_Union[_common_pb2.PolicyAction, str]] = ..., turn_evidences: _Optional[_Iterable[_Union[_common_pb2.NuggetEvidence, _Mapping]]] = ..., next_question: _Optional[str] = ..., next_card: _Optional[_Union[_session_state_pb2.ActiveCardState, _Mapping]] = ..., session_finished: _Optional[bool] = ..., trace: _Optional[_Union[TurnTraceSummary, _Mapping]] = ..., retrieved_sources: _Optional[_Iterable[_Union[_common_pb2.ChunkRef, _Mapping]]] = ..., next_question_sources: _Optional[_Iterable[_Union[_common_pb2.ChunkRef, _Mapping]]] = ...) -> None: ...

class BuildReportRequest(_message.Message):
    __slots__ = ("state",)
    STATE_FIELD_NUMBER: _ClassVar[int]
    state: _session_state_pb2.SessionState
    def __init__(self, state: _Optional[_Union[_session_state_pb2.SessionState, _Mapping]] = ...) -> None: ...

class ReportRecord(_message.Message):
    __slots__ = ("session_id", "overall_score", "jd_fit_score", "skill_reports", "out_of_kb_skills", "strengths", "cv_contradictions", "total_turns", "user_advice", "recruiter_summary", "admin_notes", "disclaimer", "trace")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    OVERALL_SCORE_FIELD_NUMBER: _ClassVar[int]
    JD_FIT_SCORE_FIELD_NUMBER: _ClassVar[int]
    SKILL_REPORTS_FIELD_NUMBER: _ClassVar[int]
    OUT_OF_KB_SKILLS_FIELD_NUMBER: _ClassVar[int]
    STRENGTHS_FIELD_NUMBER: _ClassVar[int]
    CV_CONTRADICTIONS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_TURNS_FIELD_NUMBER: _ClassVar[int]
    USER_ADVICE_FIELD_NUMBER: _ClassVar[int]
    RECRUITER_SUMMARY_FIELD_NUMBER: _ClassVar[int]
    ADMIN_NOTES_FIELD_NUMBER: _ClassVar[int]
    DISCLAIMER_FIELD_NUMBER: _ClassVar[int]
    TRACE_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    overall_score: float
    jd_fit_score: float
    skill_reports: _containers.RepeatedCompositeFieldContainer[_common_pb2.SkillReport]
    out_of_kb_skills: _containers.RepeatedCompositeFieldContainer[_common_pb2.SkillRef]
    strengths: _containers.RepeatedScalarFieldContainer[str]
    cv_contradictions: _containers.RepeatedScalarFieldContainer[str]
    total_turns: int
    user_advice: str
    recruiter_summary: str
    admin_notes: str
    disclaimer: str
    trace: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, session_id: _Optional[str] = ..., overall_score: _Optional[float] = ..., jd_fit_score: _Optional[float] = ..., skill_reports: _Optional[_Iterable[_Union[_common_pb2.SkillReport, _Mapping]]] = ..., out_of_kb_skills: _Optional[_Iterable[_Union[_common_pb2.SkillRef, _Mapping]]] = ..., strengths: _Optional[_Iterable[str]] = ..., cv_contradictions: _Optional[_Iterable[str]] = ..., total_turns: _Optional[int] = ..., user_advice: _Optional[str] = ..., recruiter_summary: _Optional[str] = ..., admin_notes: _Optional[str] = ..., disclaimer: _Optional[str] = ..., trace: _Optional[_Iterable[str]] = ...) -> None: ...

class BuildReportResponse(_message.Message):
    __slots__ = ("session_id", "overall_score", "skill_reports", "out_of_kb_skills", "total_turns", "record")
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    OVERALL_SCORE_FIELD_NUMBER: _ClassVar[int]
    SKILL_REPORTS_FIELD_NUMBER: _ClassVar[int]
    OUT_OF_KB_SKILLS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_TURNS_FIELD_NUMBER: _ClassVar[int]
    RECORD_FIELD_NUMBER: _ClassVar[int]
    session_id: str
    overall_score: float
    skill_reports: _containers.RepeatedCompositeFieldContainer[_common_pb2.SkillReport]
    out_of_kb_skills: _containers.RepeatedCompositeFieldContainer[_common_pb2.SkillRef]
    total_turns: int
    record: ReportRecord
    def __init__(self, session_id: _Optional[str] = ..., overall_score: _Optional[float] = ..., skill_reports: _Optional[_Iterable[_Union[_common_pb2.SkillReport, _Mapping]]] = ..., out_of_kb_skills: _Optional[_Iterable[_Union[_common_pb2.SkillRef, _Mapping]]] = ..., total_turns: _Optional[int] = ..., record: _Optional[_Union[ReportRecord, _Mapping]] = ...) -> None: ...
