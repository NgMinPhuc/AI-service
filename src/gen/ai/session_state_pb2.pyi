from common import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class CardKind(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CARD_KIND_UNSPECIFIED: _ClassVar[CardKind]
    CARD_KIND_MAIN: _ClassVar[CardKind]
    CARD_KIND_PROBE: _ClassVar[CardKind]
    CARD_KIND_DIAGNOSE: _ClassVar[CardKind]
CARD_KIND_UNSPECIFIED: CardKind
CARD_KIND_MAIN: CardKind
CARD_KIND_PROBE: CardKind
CARD_KIND_DIAGNOSE: CardKind

class BetaParams(_message.Message):
    __slots__ = ("alpha", "beta")
    ALPHA_FIELD_NUMBER: _ClassVar[int]
    BETA_FIELD_NUMBER: _ClassVar[int]
    alpha: float
    beta: float
    def __init__(self, alpha: _Optional[float] = ..., beta: _Optional[float] = ...) -> None: ...

class CardNuggetSnapshot(_message.Message):
    __slots__ = ("nugget_id", "text", "importance", "chunk_ids")
    NUGGET_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    IMPORTANCE_FIELD_NUMBER: _ClassVar[int]
    CHUNK_IDS_FIELD_NUMBER: _ClassVar[int]
    nugget_id: str
    text: str
    importance: _common_pb2.NuggetImportance
    chunk_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, nugget_id: _Optional[str] = ..., text: _Optional[str] = ..., importance: _Optional[_Union[_common_pb2.NuggetImportance, str]] = ..., chunk_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class ActiveCardState(_message.Message):
    __slots__ = ("card_id", "skill_id", "kind", "difficulty", "question_text", "lead_in_text", "cv_passage_id", "nuggets", "target_nugget_id")
    CARD_ID_FIELD_NUMBER: _ClassVar[int]
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    DIFFICULTY_FIELD_NUMBER: _ClassVar[int]
    QUESTION_TEXT_FIELD_NUMBER: _ClassVar[int]
    LEAD_IN_TEXT_FIELD_NUMBER: _ClassVar[int]
    CV_PASSAGE_ID_FIELD_NUMBER: _ClassVar[int]
    NUGGETS_FIELD_NUMBER: _ClassVar[int]
    TARGET_NUGGET_ID_FIELD_NUMBER: _ClassVar[int]
    card_id: str
    skill_id: str
    kind: CardKind
    difficulty: int
    question_text: str
    lead_in_text: str
    cv_passage_id: str
    nuggets: _containers.RepeatedCompositeFieldContainer[CardNuggetSnapshot]
    target_nugget_id: str
    def __init__(self, card_id: _Optional[str] = ..., skill_id: _Optional[str] = ..., kind: _Optional[_Union[CardKind, str]] = ..., difficulty: _Optional[int] = ..., question_text: _Optional[str] = ..., lead_in_text: _Optional[str] = ..., cv_passage_id: _Optional[str] = ..., nuggets: _Optional[_Iterable[_Union[CardNuggetSnapshot, _Mapping]]] = ..., target_nugget_id: _Optional[str] = ...) -> None: ...

class SkillState(_message.Message):
    __slots__ = ("skill_id", "beta", "turns_asked", "current_difficulty", "seen_chunk_ids", "evidences", "study_chunk_ids")
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    BETA_FIELD_NUMBER: _ClassVar[int]
    TURNS_ASKED_FIELD_NUMBER: _ClassVar[int]
    CURRENT_DIFFICULTY_FIELD_NUMBER: _ClassVar[int]
    SEEN_CHUNK_IDS_FIELD_NUMBER: _ClassVar[int]
    EVIDENCES_FIELD_NUMBER: _ClassVar[int]
    STUDY_CHUNK_IDS_FIELD_NUMBER: _ClassVar[int]
    skill_id: str
    beta: BetaParams
    turns_asked: int
    current_difficulty: int
    seen_chunk_ids: _containers.RepeatedScalarFieldContainer[str]
    evidences: _containers.RepeatedCompositeFieldContainer[_common_pb2.NuggetEvidence]
    study_chunk_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, skill_id: _Optional[str] = ..., beta: _Optional[_Union[BetaParams, _Mapping]] = ..., turns_asked: _Optional[int] = ..., current_difficulty: _Optional[int] = ..., seen_chunk_ids: _Optional[_Iterable[str]] = ..., evidences: _Optional[_Iterable[_Union[_common_pb2.NuggetEvidence, _Mapping]]] = ..., study_chunk_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class SessionState(_message.Message):
    __slots__ = ("schema_version", "session_id", "profile", "skill_queue", "current_skill_index", "out_of_kb_skill_ids", "skill_states", "current_card", "total_turns", "max_turns", "consecutive_guard_blocks", "asked_card_ids", "session_finished", "last_action", "prior_asked_card_ids", "planned_card_ids")
    class SkillStatesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: SkillState
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[SkillState, _Mapping]] = ...) -> None: ...
    SCHEMA_VERSION_FIELD_NUMBER: _ClassVar[int]
    SESSION_ID_FIELD_NUMBER: _ClassVar[int]
    PROFILE_FIELD_NUMBER: _ClassVar[int]
    SKILL_QUEUE_FIELD_NUMBER: _ClassVar[int]
    CURRENT_SKILL_INDEX_FIELD_NUMBER: _ClassVar[int]
    OUT_OF_KB_SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    SKILL_STATES_FIELD_NUMBER: _ClassVar[int]
    CURRENT_CARD_FIELD_NUMBER: _ClassVar[int]
    TOTAL_TURNS_FIELD_NUMBER: _ClassVar[int]
    MAX_TURNS_FIELD_NUMBER: _ClassVar[int]
    CONSECUTIVE_GUARD_BLOCKS_FIELD_NUMBER: _ClassVar[int]
    ASKED_CARD_IDS_FIELD_NUMBER: _ClassVar[int]
    SESSION_FINISHED_FIELD_NUMBER: _ClassVar[int]
    LAST_ACTION_FIELD_NUMBER: _ClassVar[int]
    PRIOR_ASKED_CARD_IDS_FIELD_NUMBER: _ClassVar[int]
    PLANNED_CARD_IDS_FIELD_NUMBER: _ClassVar[int]
    schema_version: int
    session_id: str
    profile: _common_pb2.CandidateProfile
    skill_queue: _containers.RepeatedScalarFieldContainer[str]
    current_skill_index: int
    out_of_kb_skill_ids: _containers.RepeatedScalarFieldContainer[str]
    skill_states: _containers.MessageMap[str, SkillState]
    current_card: ActiveCardState
    total_turns: int
    max_turns: int
    consecutive_guard_blocks: int
    asked_card_ids: _containers.RepeatedScalarFieldContainer[str]
    session_finished: bool
    last_action: _common_pb2.PolicyAction
    prior_asked_card_ids: _containers.RepeatedScalarFieldContainer[str]
    planned_card_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, schema_version: _Optional[int] = ..., session_id: _Optional[str] = ..., profile: _Optional[_Union[_common_pb2.CandidateProfile, _Mapping]] = ..., skill_queue: _Optional[_Iterable[str]] = ..., current_skill_index: _Optional[int] = ..., out_of_kb_skill_ids: _Optional[_Iterable[str]] = ..., skill_states: _Optional[_Mapping[str, SkillState]] = ..., current_card: _Optional[_Union[ActiveCardState, _Mapping]] = ..., total_turns: _Optional[int] = ..., max_turns: _Optional[int] = ..., consecutive_guard_blocks: _Optional[int] = ..., asked_card_ids: _Optional[_Iterable[str]] = ..., session_finished: _Optional[bool] = ..., last_action: _Optional[_Union[_common_pb2.PolicyAction, str]] = ..., prior_asked_card_ids: _Optional[_Iterable[str]] = ..., planned_card_ids: _Optional[_Iterable[str]] = ...) -> None: ...
