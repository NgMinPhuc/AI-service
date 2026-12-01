import datetime

from ai import session_state_pb2 as _session_state_pb2
from common import common_pb2 as _common_pb2
from google.protobuf import timestamp_pb2 as _timestamp_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class BuildJobStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    BUILD_JOB_STATUS_UNSPECIFIED: _ClassVar[BuildJobStatus]
    BUILD_JOB_STATUS_QUEUED: _ClassVar[BuildJobStatus]
    BUILD_JOB_STATUS_RUNNING: _ClassVar[BuildJobStatus]
    BUILD_JOB_STATUS_COMPLETED: _ClassVar[BuildJobStatus]
    BUILD_JOB_STATUS_FAILED: _ClassVar[BuildJobStatus]

class BuildJobType(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    BUILD_JOB_TYPE_UNSPECIFIED: _ClassVar[BuildJobType]
    BUILD_JOB_TYPE_INGEST: _ClassVar[BuildJobType]
    BUILD_JOB_TYPE_CARD_BANK: _ClassVar[BuildJobType]
BUILD_JOB_STATUS_UNSPECIFIED: BuildJobStatus
BUILD_JOB_STATUS_QUEUED: BuildJobStatus
BUILD_JOB_STATUS_RUNNING: BuildJobStatus
BUILD_JOB_STATUS_COMPLETED: BuildJobStatus
BUILD_JOB_STATUS_FAILED: BuildJobStatus
BUILD_JOB_TYPE_UNSPECIFIED: BuildJobType
BUILD_JOB_TYPE_INGEST: BuildJobType
BUILD_JOB_TYPE_CARD_BANK: BuildJobType

class DocumentInput(_message.Message):
    __slots__ = ("document_id", "title", "content_markdown", "source_url", "license", "attribution", "hint_skill_ids")
    DOCUMENT_ID_FIELD_NUMBER: _ClassVar[int]
    TITLE_FIELD_NUMBER: _ClassVar[int]
    CONTENT_MARKDOWN_FIELD_NUMBER: _ClassVar[int]
    SOURCE_URL_FIELD_NUMBER: _ClassVar[int]
    LICENSE_FIELD_NUMBER: _ClassVar[int]
    ATTRIBUTION_FIELD_NUMBER: _ClassVar[int]
    HINT_SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    document_id: str
    title: str
    content_markdown: str
    source_url: str
    license: str
    attribution: str
    hint_skill_ids: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, document_id: _Optional[str] = ..., title: _Optional[str] = ..., content_markdown: _Optional[str] = ..., source_url: _Optional[str] = ..., license: _Optional[str] = ..., attribution: _Optional[str] = ..., hint_skill_ids: _Optional[_Iterable[str]] = ...) -> None: ...

class IngestDocumentsRequest(_message.Message):
    __slots__ = ("documents", "overwrite_existing")
    DOCUMENTS_FIELD_NUMBER: _ClassVar[int]
    OVERWRITE_EXISTING_FIELD_NUMBER: _ClassVar[int]
    documents: _containers.RepeatedCompositeFieldContainer[DocumentInput]
    overwrite_existing: bool
    def __init__(self, documents: _Optional[_Iterable[_Union[DocumentInput, _Mapping]]] = ..., overwrite_existing: _Optional[bool] = ...) -> None: ...

class IngestDocumentsResponse(_message.Message):
    __slots__ = ("job_id", "status", "documents_accepted")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    DOCUMENTS_ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    status: BuildJobStatus
    documents_accepted: int
    def __init__(self, job_id: _Optional[str] = ..., status: _Optional[_Union[BuildJobStatus, str]] = ..., documents_accepted: _Optional[int] = ...) -> None: ...

class BuildCardBankRequest(_message.Message):
    __slots__ = ("skill_ids", "target_main_cards_per_skill", "resume_job_id")
    SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    TARGET_MAIN_CARDS_PER_SKILL_FIELD_NUMBER: _ClassVar[int]
    RESUME_JOB_ID_FIELD_NUMBER: _ClassVar[int]
    skill_ids: _containers.RepeatedScalarFieldContainer[str]
    target_main_cards_per_skill: int
    resume_job_id: str
    def __init__(self, skill_ids: _Optional[_Iterable[str]] = ..., target_main_cards_per_skill: _Optional[int] = ..., resume_job_id: _Optional[str] = ...) -> None: ...

class BuildCardBankResponse(_message.Message):
    __slots__ = ("job_id", "status")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    status: BuildJobStatus
    def __init__(self, job_id: _Optional[str] = ..., status: _Optional[_Union[BuildJobStatus, str]] = ...) -> None: ...

class AdminNugget(_message.Message):
    __slots__ = ("nugget_id", "text", "importance", "chunk_ids", "verified")
    NUGGET_ID_FIELD_NUMBER: _ClassVar[int]
    TEXT_FIELD_NUMBER: _ClassVar[int]
    IMPORTANCE_FIELD_NUMBER: _ClassVar[int]
    CHUNK_IDS_FIELD_NUMBER: _ClassVar[int]
    VERIFIED_FIELD_NUMBER: _ClassVar[int]
    nugget_id: str
    text: str
    importance: _common_pb2.NuggetImportance
    chunk_ids: _containers.RepeatedScalarFieldContainer[str]
    verified: bool
    def __init__(self, nugget_id: _Optional[str] = ..., text: _Optional[str] = ..., importance: _Optional[_Union[_common_pb2.NuggetImportance, str]] = ..., chunk_ids: _Optional[_Iterable[str]] = ..., verified: _Optional[bool] = ...) -> None: ...

class AdminCard(_message.Message):
    __slots__ = ("card_id", "skill_ids", "kind", "question_text", "difficulty", "parent_card_id", "nuggets", "rejected", "rejected_at", "created_at")
    CARD_ID_FIELD_NUMBER: _ClassVar[int]
    SKILL_IDS_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    QUESTION_TEXT_FIELD_NUMBER: _ClassVar[int]
    DIFFICULTY_FIELD_NUMBER: _ClassVar[int]
    PARENT_CARD_ID_FIELD_NUMBER: _ClassVar[int]
    NUGGETS_FIELD_NUMBER: _ClassVar[int]
    REJECTED_FIELD_NUMBER: _ClassVar[int]
    REJECTED_AT_FIELD_NUMBER: _ClassVar[int]
    CREATED_AT_FIELD_NUMBER: _ClassVar[int]
    card_id: str
    skill_ids: _containers.RepeatedScalarFieldContainer[str]
    kind: _session_state_pb2.CardKind
    question_text: str
    difficulty: int
    parent_card_id: str
    nuggets: _containers.RepeatedCompositeFieldContainer[AdminNugget]
    rejected: bool
    rejected_at: _timestamp_pb2.Timestamp
    created_at: _timestamp_pb2.Timestamp
    def __init__(self, card_id: _Optional[str] = ..., skill_ids: _Optional[_Iterable[str]] = ..., kind: _Optional[_Union[_session_state_pb2.CardKind, str]] = ..., question_text: _Optional[str] = ..., difficulty: _Optional[int] = ..., parent_card_id: _Optional[str] = ..., nuggets: _Optional[_Iterable[_Union[AdminNugget, _Mapping]]] = ..., rejected: _Optional[bool] = ..., rejected_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., created_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class ListCardsRequest(_message.Message):
    __slots__ = ("page", "skill_id", "kind", "include_rejected")
    PAGE_FIELD_NUMBER: _ClassVar[int]
    SKILL_ID_FIELD_NUMBER: _ClassVar[int]
    KIND_FIELD_NUMBER: _ClassVar[int]
    INCLUDE_REJECTED_FIELD_NUMBER: _ClassVar[int]
    page: _common_pb2.PageRequest
    skill_id: str
    kind: _session_state_pb2.CardKind
    include_rejected: bool
    def __init__(self, page: _Optional[_Union[_common_pb2.PageRequest, _Mapping]] = ..., skill_id: _Optional[str] = ..., kind: _Optional[_Union[_session_state_pb2.CardKind, str]] = ..., include_rejected: _Optional[bool] = ...) -> None: ...

class ListCardsResponse(_message.Message):
    __slots__ = ("cards", "page")
    CARDS_FIELD_NUMBER: _ClassVar[int]
    PAGE_FIELD_NUMBER: _ClassVar[int]
    cards: _containers.RepeatedCompositeFieldContainer[AdminCard]
    page: _common_pb2.PageResponse
    def __init__(self, cards: _Optional[_Iterable[_Union[AdminCard, _Mapping]]] = ..., page: _Optional[_Union[_common_pb2.PageResponse, _Mapping]] = ...) -> None: ...

class RejectCardRequest(_message.Message):
    __slots__ = ("card_id", "reason")
    CARD_ID_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    card_id: str
    reason: str
    def __init__(self, card_id: _Optional[str] = ..., reason: _Optional[str] = ...) -> None: ...

class RejectCardResponse(_message.Message):
    __slots__ = ("card_id", "rejected_at")
    CARD_ID_FIELD_NUMBER: _ClassVar[int]
    REJECTED_AT_FIELD_NUMBER: _ClassVar[int]
    card_id: str
    rejected_at: _timestamp_pb2.Timestamp
    def __init__(self, card_id: _Optional[str] = ..., rejected_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...

class GetBuildJobRequest(_message.Message):
    __slots__ = ("job_id",)
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    def __init__(self, job_id: _Optional[str] = ...) -> None: ...

class GetBuildJobResponse(_message.Message):
    __slots__ = ("job_id", "job_type", "status", "total_items", "processed_items", "failed_items", "cards_created", "cards_verified", "estimated_cost_usd", "error_message", "started_at", "finished_at")
    JOB_ID_FIELD_NUMBER: _ClassVar[int]
    JOB_TYPE_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    TOTAL_ITEMS_FIELD_NUMBER: _ClassVar[int]
    PROCESSED_ITEMS_FIELD_NUMBER: _ClassVar[int]
    FAILED_ITEMS_FIELD_NUMBER: _ClassVar[int]
    CARDS_CREATED_FIELD_NUMBER: _ClassVar[int]
    CARDS_VERIFIED_FIELD_NUMBER: _ClassVar[int]
    ESTIMATED_COST_USD_FIELD_NUMBER: _ClassVar[int]
    ERROR_MESSAGE_FIELD_NUMBER: _ClassVar[int]
    STARTED_AT_FIELD_NUMBER: _ClassVar[int]
    FINISHED_AT_FIELD_NUMBER: _ClassVar[int]
    job_id: str
    job_type: BuildJobType
    status: BuildJobStatus
    total_items: int
    processed_items: int
    failed_items: int
    cards_created: int
    cards_verified: int
    estimated_cost_usd: float
    error_message: str
    started_at: _timestamp_pb2.Timestamp
    finished_at: _timestamp_pb2.Timestamp
    def __init__(self, job_id: _Optional[str] = ..., job_type: _Optional[_Union[BuildJobType, str]] = ..., status: _Optional[_Union[BuildJobStatus, str]] = ..., total_items: _Optional[int] = ..., processed_items: _Optional[int] = ..., failed_items: _Optional[int] = ..., cards_created: _Optional[int] = ..., cards_verified: _Optional[int] = ..., estimated_cost_usd: _Optional[float] = ..., error_message: _Optional[str] = ..., started_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., finished_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ...) -> None: ...
