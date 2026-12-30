from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class Role(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    ROLE_UNSPECIFIED: _ClassVar[Role]
    ROLE_CANDIDATE: _ClassVar[Role]
    ROLE_ADMIN: _ClassVar[Role]
    ROLE_SERVICE: _ClassVar[Role]

class SkillLevel(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    SKILL_LEVEL_UNSPECIFIED: _ClassVar[SkillLevel]
    SKILL_LEVEL_JUNIOR: _ClassVar[SkillLevel]
    SKILL_LEVEL_MID: _ClassVar[SkillLevel]
    SKILL_LEVEL_SENIOR: _ClassVar[SkillLevel]

class NuggetImportance(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    NUGGET_IMPORTANCE_UNSPECIFIED: _ClassVar[NuggetImportance]
    NUGGET_IMPORTANCE_CORE: _ClassVar[NuggetImportance]
    NUGGET_IMPORTANCE_DETAIL: _ClassVar[NuggetImportance]

class NuggetLabel(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    NUGGET_LABEL_UNSPECIFIED: _ClassVar[NuggetLabel]
    NUGGET_LABEL_COVERED: _ClassVar[NuggetLabel]
    NUGGET_LABEL_PARTIAL: _ClassVar[NuggetLabel]
    NUGGET_LABEL_MISSING: _ClassVar[NuggetLabel]
    NUGGET_LABEL_CONTRADICTED: _ClassVar[NuggetLabel]
    NUGGET_LABEL_OUT_OF_EVIDENCE: _ClassVar[NuggetLabel]

class CvPassageType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CV_PASSAGE_TYPE_UNSPECIFIED: _ClassVar[CvPassageType]
    CV_PASSAGE_TYPE_PROJECT: _ClassVar[CvPassageType]
    CV_PASSAGE_TYPE_EXPERIENCE: _ClassVar[CvPassageType]
    CV_PASSAGE_TYPE_SUMMARY: _ClassVar[CvPassageType]
    CV_PASSAGE_TYPE_EDUCATION: _ClassVar[CvPassageType]
    CV_PASSAGE_TYPE_OTHER: _ClassVar[CvPassageType]

class PolicyAction(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    POLICY_ACTION_UNSPECIFIED: _ClassVar[PolicyAction]
    POLICY_ACTION_ADVANCE: _ClassVar[PolicyAction]
    POLICY_ACTION_PROBE: _ClassVar[PolicyAction]
    POLICY_ACTION_DIAGNOSE: _ClassVar[PolicyAction]
    POLICY_ACTION_SWITCH_SKILL: _ClassVar[PolicyAction]
    POLICY_ACTION_REPEAT: _ClassVar[PolicyAction]
    POLICY_ACTION_END_SESSION: _ClassVar[PolicyAction]

class GuardVerdict(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    GUARD_VERDICT_UNSPECIFIED: _ClassVar[GuardVerdict]
    GUARD_VERDICT_PASS: _ClassVar[GuardVerdict]
    GUARD_VERDICT_TOO_SHORT: _ClassVar[GuardVerdict]
    GUARD_VERDICT_TOO_LONG: _ClassVar[GuardVerdict]
    GUARD_VERDICT_OFF_TOPIC: _ClassVar[GuardVerdict]
    GUARD_VERDICT_INJECTION: _ClassVar[GuardVerdict]
ROLE_UNSPECIFIED: Role
ROLE_CANDIDATE: Role
ROLE_ADMIN: Role
ROLE_SERVICE: Role
SKILL_LEVEL_UNSPECIFIED: SkillLevel
SKILL_LEVEL_JUNIOR: SkillLevel
SKILL_LEVEL_MID: SkillLevel
SKILL_LEVEL_SENIOR: SkillLevel
NUGGET_IMPORTANCE_UNSPECIFIED: NuggetImportance
NUGGET_IMPORTANCE_CORE: NuggetImportance
NUGGET_IMPORTANCE_DETAIL: NuggetImportance
NUGGET_LABEL_UNSPECIFIED: NuggetLabel
NUGGET_LABEL_COVERED: NuggetLabel
NUGGET_LABEL_PARTIAL: NuggetLabel
NUGGET_LABEL_MISSING: NuggetLabel
NUGGET_LABEL_CONTRADICTED: NuggetLabel
NUGGET_LABEL_OUT_OF_EVIDENCE: NuggetLabel
CV_PASSAGE_TYPE_UNSPECIFIED: CvPassageType
CV_PASSAGE_TYPE_PROJECT: CvPassageType
CV_PASSAGE_TYPE_EXPERIENCE: CvPassageType
CV_PASSAGE_TYPE_SUMMARY: CvPassageType
CV_PASSAGE_TYPE_EDUCATION: CvPassageType
CV_PASSAGE_TYPE_OTHER: CvPassageType
POLICY_ACTION_UNSPECIFIED: PolicyAction
POLICY_ACTION_ADVANCE: PolicyAction
POLICY_ACTION_PROBE: PolicyAction
POLICY_ACTION_DIAGNOSE: PolicyAction
POLICY_ACTION_SWITCH_SKILL: PolicyAction
POLICY_ACTION_REPEAT: PolicyAction
POLICY_ACTION_END_SESSION: PolicyAction
GUARD_VERDICT_UNSPECIFIED: GuardVerdict
GUARD_VERDICT_PASS: GuardVerdict
GUARD_VERDICT_TOO_SHORT: GuardVerdict
GUARD_VERDICT_TOO_LONG: GuardVerdict
GUARD_VERDICT_OFF_TOPIC: GuardVerdict
GUARD_VERDICT_INJECTION: GuardVerdict

class PageRequest(_message.Message):
    __slots__ = ("page_size", "page_token")
    PAGE_SIZE_FIELD_NUMBER: _ClassVar[int]
    PAGE_TOKEN_FIELD_NUMBER: _ClassVar[int]
    page_size: int
    page_token: str
    def __init__(self, page_size: _Optional[int] = ..., page_token: _Optional[str] = ...) -> None: ...

class PageResponse(_message.Message):
    __slots__ = ("next_page_token", "total_size")
    NEXT_PAGE_TOKEN_FIELD_NUMBER: _ClassVar[int]
    TOTAL_SIZE_FIELD_NUMBER: _ClassVar[int]
    next_page_token: str
    total_size: int
    def __init__(self, next_page_token: _Optional[str] = ..., total_size: _Optional[int] = ...) -> None: ...

class SkillRef(_message.Message):
    __slots__ = ("skill_id", "name")
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    skill_id: str
    name: str
    def __init__(self, skill_id: _Optional[str] = ..., name: _Optional[str] = ...) -> None: ...

class ChunkRef(_message.Message):
    __slots__ = ("chunk_id", "document_id", "document_title", "heading_path", "text", "skill_ids", "source_url", "license", "attribution")
    CHUNK_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_TITLE_FIELD_NUMBER: _ClassVar[int]
    HEADING_PATH_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    SOURCE_URL_FIELD_NUMBER: _ClassVar[int]
    LICENSE_FIELD_NUMBER: _ClassVar[int]
    ATTRIBUTION_FIELD_NUMBER: _ClassVar[int]
    chunk_id: str
    document_id: str
    document_title: str
    heading_path: str
    text: str
    skill_ids: _containers.RepeatedScalarFieldContainer[str]
    source_url: str
    license: str
    attribution: str
    def __init__(self, chunk_id: _Optional[str] = ..., document_id: _Optional[str] = ..., document_title: _Optional[str] = ..., heading_path: _Optional[str] = ..., text: _Optional[str] = ..., skill_ids: _Optional[_Iterable[str]] = ..., source_url: _Optional[str] = ..., license: _Optional[str] = ..., attribution: _Optional[str] = ...) -> None: ...

class SkillScore(_message.Message):
    __slots__ = ("mean", "ci_lower", "ci_upper", "alpha", "beta")
    MEAN_FIELD_NUMBER: _ClassVar[int]
    CI_LOWER_FIELD_NUMBER: _ClassVar[int]
    CI_UPPER_FIELD_NUMBER: _ClassVar[int]
    ALPHA_FIELD_NUMBER: _ClassVar[int]
    BETA_FIELD_NUMBER: _ClassVar[int]
    mean: float
    ci_lower: float
    ci_upper: float
    alpha: float
    beta: float
    def __init__(self, mean: _Optional[float] = ..., ci_lower: _Optional[float] = ..., ci_upper: _Optional[float] = ..., alpha: _Optional[float] = ..., beta: _Optional[float] = ...) -> None: ...

class NuggetEvidence(_message.Message):
    __slots__ = ("skill_id", "nugget_id", "nugget_text", "importance", "label", "quote", "card_id", "chunk_ids")
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    NUGGET_ID_FIELD_NUMBER: _ClassVar[int]
    NUGGET_TEXT_FIELD_NUMBER: _ClassVar[int]
    IMPORTANCE_FIELD_NUMBER: _ClassVar[int]
    LABEL_FIELD_NUMBER: _ClassVar[int]
    QUOTE_FIELD_NUMBER: _ClassVar[int]
    CARD_ID_FIELD_NUMBER: _ClassVar[int]
    CHUNK_IDS_FIELD_NUMBER: _ClassVar[int]
    skill_id: str
    nugget_id: str
    nugget_text: str
    importance: NuggetImportance
    label: NuggetLabel
    quote: str
    card_id: str
    chunk_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, skill_id: _Optional[str] = ..., nugget_id: _Optional[str] = ..., nugget_text: _Optional[str] = ..., importance: _Optional[_Union[NuggetImportance, str]] = ..., label: _Optional[_Union[NuggetLabel, str]] = ..., quote: _Optional[str] = ..., card_id: _Optional[str] = ..., chunk_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class SkillReport(_message.Message):
    __slots__ = ("skill_id", "skill_name", "score", "nuggets", "study_materials", "turns_asked")
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    SKILL_NAME_FIELD_NUMBER: _ClassVar[int]
    SCORE_FIELD_NUMBER: _ClassVar[int]
    NUGGETS_FIELD_NUMBER: _ClassVar[int]
    STUDY_MATERIALS_FIELD_NUMBER: _ClassVar[int]
    TURNS_ASKED_FIELD_NUMBER: _ClassVar[int]
    skill_id: str
    skill_name: str
    score: SkillScore
    nuggets: _containers.RepeatedCompositeFieldContainer[NuggetEvidence]
    study_materials: _containers.RepeatedCompositeFieldContainer[ChunkRef]
    turns_asked: int
    def __init__(self, skill_id: _Optional[str] = ..., skill_name: _Optional[str] = ..., score: _Optional[_Union[SkillScore, _Mapping]] = ..., nuggets: _Optional[_Iterable[_Union[NuggetEvidence, _Mapping]]] = ..., study_materials: _Optional[_Iterable[_Union[ChunkRef, _Mapping]]] = ..., turns_asked: _Optional[int] = ...) -> None: ...

class CvPassage(_message.Message):
    __slots__ = ("passage_id", "type", "text", "embedding")
    PASSAGE_ID_FIELD_NUMBER: _ClassVar[int]
    TYPE_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    EMBEDDING_FIELD_NUMBER: _ClassVar[int]
    passage_id: str
    type: CvPassageType
    text: str
    embedding: _containers.RepeatedScalarFieldContainer[float]
    def __init__(self, passage_id: _Optional[str] = ..., type: _Optional[_Union[CvPassageType, str]] = ..., text: _Optional[str] = ..., embedding: _Optional[_Iterable[float]] = ...) -> None: ...

class JdSkill(_message.Message):
    __slots__ = ("skill_id", "required_level", "weight")
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    REQUIRED_LEVEL_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_FIELD_NUMBER: _ClassVar[int]
    skill_id: str
    required_level: SkillLevel
    weight: float
    def __init__(self, skill_id: _Optional[str] = ..., required_level: _Optional[_Union[SkillLevel, str]] = ..., weight: _Optional[float] = ...) -> None: ...

class CandidateProfile(_message.Message):
    __slots__ = ("cv_id", "jd_id", "target_level", "cv_skill_ids", "jd_skills", "gap_skill_ids", "cv_passages", "jd_title", "jd_text")
    CV_ID_FIELD_NUMBER: _ClassVar[int]
    JD_ID_FIELD_NUMBER: _ClassVar[int]
    TARGET_LEVEL_FIELD_NUMBER: _ClassVar[int]
    CV_SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    JD_SKILLS_FIELD_NUMBER: _ClassVar[int]
    GAP_SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    CV_PASSAGES_FIELD_NUMBER: _ClassVar[int]
    JD_TITLE_FIELD_NUMBER: _ClassVar[int]
    JD_TEXT_FIELD_NUMBER: _ClassVar[int]
    cv_id: str
    jd_id: str
    target_level: SkillLevel
    cv_skill_ids: _containers.RepeatedScalarFieldContainer[str]
    jd_skills: _containers.RepeatedCompositeFieldContainer[JdSkill]
    gap_skill_ids: _containers.RepeatedScalarFieldContainer[str]
    cv_passages: _containers.RepeatedCompositeFieldContainer[CvPassage]
    jd_title: str
    jd_text: str
    def __init__(self, cv_id: _Optional[str] = ..., jd_id: _Optional[str] = ..., target_level: _Optional[_Union[SkillLevel, str]] = ..., cv_skill_ids: _Optional[_Iterable[str]] = ..., jd_skills: _Optional[_Iterable[_Union[JdSkill, _Mapping]]] = ..., gap_skill_ids: _Optional[_Iterable[str]] = ..., cv_passages: _Optional[_Iterable[_Union[CvPassage, _Mapping]]] = ..., jd_title: _Optional[str] = ..., jd_text: _Optional[str] = ...) -> None: ...
