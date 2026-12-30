"""Bidirectional mapper between domain SessionState / Report and protobuf messages."""

from __future__ import annotations

from collections.abc import Mapping

from ai import session_service_pb2, session_state_pb2
from common import common_pb2

from ai_service.domain.errors import ValidationError
from ai_service.domain.models import CardKind, NuggetImportance, ReportRecord
from ai_service.domain.policy import (
    ActiveCardState,
    BetaParams,
    CandidateProfile,
    CardNuggetSnapshot,
    CvPassage,
    CvPassageType,
    JdSkill,
    NuggetEvidence,
    NuggetLabel,
    PolicyAction,
    SessionReportData,
    SessionState,
    SkillLevel,
    SkillState,
)


class SchemaVersionError(ValidationError):
    """Raised when SessionState.schema_version does not match expected version.

    gRPC servicers map this to `grpc.StatusCode.FAILED_PRECONDITION`.
    """

    grpc_status_name: str = "FAILED_PRECONDITION"


_SKILL_LEVEL_TO_PB: dict[SkillLevel, common_pb2.SkillLevel] = {
    SkillLevel.UNSPECIFIED: common_pb2.SKILL_LEVEL_UNSPECIFIED,
    SkillLevel.JUNIOR: common_pb2.SKILL_LEVEL_JUNIOR,
    SkillLevel.MID: common_pb2.SKILL_LEVEL_MID,
    SkillLevel.SENIOR: common_pb2.SKILL_LEVEL_SENIOR,
}
_SKILL_LEVEL_FROM_PB: dict[int, SkillLevel] = {v: k for k, v in _SKILL_LEVEL_TO_PB.items()}

_IMPORTANCE_TO_PB: dict[NuggetImportance, common_pb2.NuggetImportance] = {
    NuggetImportance.CORE: common_pb2.NUGGET_IMPORTANCE_CORE,
    NuggetImportance.DETAIL: common_pb2.NUGGET_IMPORTANCE_DETAIL,
}
_IMPORTANCE_FROM_PB: dict[int, NuggetImportance] = {v: k for k, v in _IMPORTANCE_TO_PB.items()}

_LABEL_TO_PB: dict[NuggetLabel, common_pb2.NuggetLabel] = {
    NuggetLabel.COVERED: common_pb2.NUGGET_LABEL_COVERED,
    NuggetLabel.PARTIAL: common_pb2.NUGGET_LABEL_PARTIAL,
    NuggetLabel.MISSING: common_pb2.NUGGET_LABEL_MISSING,
    NuggetLabel.CONTRADICTED: common_pb2.NUGGET_LABEL_CONTRADICTED,
    NuggetLabel.OUT_OF_EVIDENCE: common_pb2.NUGGET_LABEL_OUT_OF_EVIDENCE,
}
_LABEL_FROM_PB: dict[int, NuggetLabel] = {v: k for k, v in _LABEL_TO_PB.items()}

_ACTION_TO_PB: dict[PolicyAction, common_pb2.PolicyAction] = {
    PolicyAction.UNSPECIFIED: common_pb2.POLICY_ACTION_UNSPECIFIED,
    PolicyAction.ADVANCE: common_pb2.POLICY_ACTION_ADVANCE,
    PolicyAction.PROBE: common_pb2.POLICY_ACTION_PROBE,
    PolicyAction.DIAGNOSE: common_pb2.POLICY_ACTION_DIAGNOSE,
    PolicyAction.SWITCH_SKILL: common_pb2.POLICY_ACTION_SWITCH_SKILL,
    PolicyAction.REPEAT: common_pb2.POLICY_ACTION_REPEAT,
    PolicyAction.END_SESSION: common_pb2.POLICY_ACTION_END_SESSION,
}
_ACTION_FROM_PB: dict[int, PolicyAction] = {v: k for k, v in _ACTION_TO_PB.items()}

_CARD_KIND_TO_PB: dict[CardKind, session_state_pb2.CardKind] = {
    CardKind.MAIN: session_state_pb2.CARD_KIND_MAIN,
    CardKind.PROBE: session_state_pb2.CARD_KIND_PROBE,
    CardKind.DIAGNOSE: session_state_pb2.CARD_KIND_DIAGNOSE,
}
_CARD_KIND_FROM_PB: dict[int, CardKind] = {v: k for k, v in _CARD_KIND_TO_PB.items()}

_PASSAGE_TYPE_TO_PB: dict[CvPassageType, common_pb2.CvPassageType] = {
    CvPassageType.UNSPECIFIED: common_pb2.CV_PASSAGE_TYPE_UNSPECIFIED,
    CvPassageType.PROJECT: common_pb2.CV_PASSAGE_TYPE_PROJECT,
    CvPassageType.EXPERIENCE: common_pb2.CV_PASSAGE_TYPE_EXPERIENCE,
    CvPassageType.SUMMARY: common_pb2.CV_PASSAGE_TYPE_SUMMARY,
    CvPassageType.EDUCATION: common_pb2.CV_PASSAGE_TYPE_EDUCATION,
    CvPassageType.OTHER: common_pb2.CV_PASSAGE_TYPE_OTHER,
}
_PASSAGE_TYPE_FROM_PB: dict[int, CvPassageType] = {v: k for k, v in _PASSAGE_TYPE_TO_PB.items()}


def profile_from_proto(pb: common_pb2.CandidateProfile) -> CandidateProfile:
    return CandidateProfile(
        cv_id=pb.cv_id,
        jd_id=pb.jd_id,
        target_level=_SKILL_LEVEL_FROM_PB.get(pb.target_level, SkillLevel.UNSPECIFIED),
        cv_skill_ids=tuple(pb.cv_skill_ids),
        jd_skills=tuple(
            JdSkill(
                skill_id=s.skill_id,
                required_level=_SKILL_LEVEL_FROM_PB.get(s.required_level, SkillLevel.UNSPECIFIED),
                weight=float(s.weight),
            )
            for s in pb.jd_skills
        ),
        gap_skill_ids=tuple(pb.gap_skill_ids),
        cv_passages=tuple(
            CvPassage(
                passage_id=p.passage_id,
                passage_type=_PASSAGE_TYPE_FROM_PB.get(p.type, CvPassageType.OTHER),
                text=p.text,
                embedding=tuple(float(x) for x in p.embedding),
            )
            for p in pb.cv_passages
        ),
        jd_title=pb.jd_title,
        jd_text=pb.jd_text,
    )


def profile_to_proto(profile: CandidateProfile) -> common_pb2.CandidateProfile:
    return common_pb2.CandidateProfile(
        cv_id=profile.cv_id,
        jd_id=profile.jd_id,
        target_level=_SKILL_LEVEL_TO_PB.get(
            profile.target_level, common_pb2.SKILL_LEVEL_UNSPECIFIED
        ),
        cv_skill_ids=list(profile.cv_skill_ids),
        jd_skills=[
            common_pb2.JdSkill(
                skill_id=s.skill_id,
                required_level=_SKILL_LEVEL_TO_PB.get(
                    s.required_level, common_pb2.SKILL_LEVEL_UNSPECIFIED
                ),
                weight=s.weight,
            )
            for s in profile.jd_skills
        ],
        gap_skill_ids=list(profile.gap_skill_ids),
        cv_passages=[
            common_pb2.CvPassage(
                passage_id=p.passage_id,
                type=_PASSAGE_TYPE_TO_PB.get(p.passage_type, common_pb2.CV_PASSAGE_TYPE_OTHER),
                text=p.text,
                embedding=list(p.embedding),
            )
            for p in profile.cv_passages
        ],
    )


def active_card_from_proto(pb: session_state_pb2.ActiveCardState) -> ActiveCardState:
    return ActiveCardState(
        card_id=pb.card_id,
        skill_id=pb.skill_id,
        kind=_CARD_KIND_FROM_PB.get(pb.kind, CardKind.MAIN),
        difficulty=int(pb.difficulty),
        question_text=pb.question_text,
        lead_in_text=pb.lead_in_text,
        cv_passage_id=pb.cv_passage_id,
        nuggets=tuple(
            CardNuggetSnapshot(
                nugget_id=n.nugget_id,
                text=n.text,
                importance=_IMPORTANCE_FROM_PB.get(n.importance, NuggetImportance.CORE),
                chunk_ids=tuple(n.chunk_ids),
            )
            for n in pb.nuggets
        ),
        target_nugget_id=pb.target_nugget_id,
    )


def active_card_to_proto(card: ActiveCardState) -> session_state_pb2.ActiveCardState:
    return session_state_pb2.ActiveCardState(
        card_id=card.card_id,
        skill_id=card.skill_id,
        kind=_CARD_KIND_TO_PB.get(card.kind, session_state_pb2.CARD_KIND_MAIN),
        difficulty=card.difficulty,
        question_text=card.question_text,
        lead_in_text=card.lead_in_text,
        cv_passage_id=card.cv_passage_id,
        nuggets=[
            session_state_pb2.CardNuggetSnapshot(
                nugget_id=n.nugget_id,
                text=n.text,
                importance=_IMPORTANCE_TO_PB.get(
                    n.importance, common_pb2.NUGGET_IMPORTANCE_CORE
                ),
                chunk_ids=list(n.chunk_ids),
            )
            for n in card.nuggets
        ],
        target_nugget_id=card.target_nugget_id,
    )


def nugget_evidence_from_proto(pb: common_pb2.NuggetEvidence) -> NuggetEvidence:
    return NuggetEvidence(
        skill_id=pb.skill_id,
        nugget_id=pb.nugget_id,
        nugget_text=pb.nugget_text,
        importance=_IMPORTANCE_FROM_PB.get(pb.importance, NuggetImportance.CORE),
        label=_LABEL_FROM_PB.get(pb.label, NuggetLabel.MISSING),
        quote=pb.quote,
        card_id=pb.card_id,
        chunk_ids=tuple(pb.chunk_ids),
    )


def nugget_evidence_to_proto(ev: NuggetEvidence) -> common_pb2.NuggetEvidence:
    return common_pb2.NuggetEvidence(
        skill_id=ev.skill_id,
        nugget_id=ev.nugget_id,
        nugget_text=ev.nugget_text,
        importance=_IMPORTANCE_TO_PB.get(ev.importance, common_pb2.NUGGET_IMPORTANCE_CORE),
        label=_LABEL_TO_PB.get(ev.label, common_pb2.NUGGET_LABEL_MISSING),
        quote=ev.quote,
        card_id=ev.card_id,
        chunk_ids=list(ev.chunk_ids),
    )


def session_state_from_proto(
    pb: session_state_pb2.SessionState,
    *,
    expected_schema_version: int = 1,
) -> SessionState:
    """Convert protobuf SessionState to domain SessionState, validating schema_version."""
    if pb.schema_version != expected_schema_version:
        raise SchemaVersionError(
            f"Unsupported SessionState.schema_version={pb.schema_version} "
            f"(expected {expected_schema_version})"
        )

    skill_states: dict[str, SkillState] = {}
    for sid, ss_pb in pb.skill_states.items():
        skill_states[sid] = SkillState(
            skill_id=ss_pb.skill_id or sid,
            beta=BetaParams(
                alpha=float(ss_pb.beta.alpha) if ss_pb.HasField("beta") else 1.0,
                beta=float(ss_pb.beta.beta) if ss_pb.HasField("beta") else 1.0,
            ),
            turns_asked=int(ss_pb.turns_asked),
            current_difficulty=int(ss_pb.current_difficulty),
            seen_chunk_ids=tuple(ss_pb.seen_chunk_ids),
            evidences=tuple(nugget_evidence_from_proto(e) for e in ss_pb.evidences),
            study_chunk_ids=tuple(ss_pb.study_chunk_ids),
        )

    current_card = (
        active_card_from_proto(pb.current_card)
        if pb.HasField("current_card") and pb.current_card.card_id
        else None
    )

    return SessionState(
        schema_version=int(pb.schema_version),
        session_id=pb.session_id,
        profile=profile_from_proto(pb.profile),
        skill_queue=tuple(pb.skill_queue),
        current_skill_index=int(pb.current_skill_index),
        out_of_kb_skill_ids=tuple(pb.out_of_kb_skill_ids),
        skill_states=skill_states,
        current_card=current_card,
        total_turns=int(pb.total_turns),
        max_turns=int(pb.max_turns),
        consecutive_guard_blocks=int(pb.consecutive_guard_blocks),
        asked_card_ids=tuple(pb.asked_card_ids),
        prior_asked_card_ids=tuple(pb.prior_asked_card_ids),
        planned_card_ids=tuple(pb.planned_card_ids),
        session_finished=bool(pb.session_finished),
        last_action=_ACTION_FROM_PB.get(pb.last_action, PolicyAction.UNSPECIFIED),
    )


def session_state_to_proto(state: SessionState) -> session_state_pb2.SessionState:
    """Convert domain SessionState to protobuf SessionState."""
    skill_states_pb: dict[str, session_state_pb2.SkillState] = {}
    for sid, ss in state.skill_states.items():
        skill_states_pb[sid] = session_state_pb2.SkillState(
            skill_id=ss.skill_id,
            beta=session_state_pb2.BetaParams(alpha=ss.beta.alpha, beta=ss.beta.beta),
            turns_asked=ss.turns_asked,
            current_difficulty=ss.current_difficulty,
            seen_chunk_ids=list(ss.seen_chunk_ids),
            evidences=[nugget_evidence_to_proto(e) for e in ss.evidences],
            study_chunk_ids=list(ss.study_chunk_ids),
        )

    pb = session_state_pb2.SessionState(
        schema_version=state.schema_version,
        session_id=state.session_id,
        profile=profile_to_proto(state.profile),
        skill_queue=list(state.skill_queue),
        current_skill_index=state.current_skill_index,
        out_of_kb_skill_ids=list(state.out_of_kb_skill_ids),
        skill_states=skill_states_pb,
        total_turns=state.total_turns,
        max_turns=state.max_turns,
        consecutive_guard_blocks=state.consecutive_guard_blocks,
        asked_card_ids=list(state.asked_card_ids),
        prior_asked_card_ids=list(state.prior_asked_card_ids),
        planned_card_ids=list(state.planned_card_ids),
        session_finished=state.session_finished,
        last_action=_ACTION_TO_PB.get(state.last_action, common_pb2.POLICY_ACTION_UNSPECIFIED),
    )
    if state.current_card is not None:
        pb.current_card.CopyFrom(active_card_to_proto(state.current_card))
    return pb


def report_to_proto(
    report: SessionReportData,
    *,
    chunk_lookup: Mapping[str, common_pb2.ChunkRef] | None = None,
    skill_names: Mapping[str, str] | None = None,
    record: ReportRecord | None = None,
) -> session_service_pb2.BuildReportResponse:
    """Convert domain SessionReportData (+ optional ReportRecord) to BuildReportResponse."""
    chunks = chunk_lookup or {}
    names = skill_names or {}

    skill_reports_pb: list[common_pb2.SkillReport] = []
    for sr in report.skill_reports:
        study_refs = [
            chunks[cid] if cid in chunks else common_pb2.ChunkRef(chunk_id=cid)
            for cid in sr.study_chunk_ids
        ]
        skill_reports_pb.append(
            common_pb2.SkillReport(
                skill_id=sr.skill_id,
                skill_name=sr.skill_name,
                score=common_pb2.SkillScore(
                    mean=sr.score.mean,
                    ci_lower=sr.score.ci_lower,
                    ci_upper=sr.score.ci_upper,
                    alpha=sr.score.alpha,
                    beta=sr.score.beta,
                ),
                nuggets=[nugget_evidence_to_proto(n) for n in sr.nuggets],
                study_materials=study_refs,
                turns_asked=sr.turns_asked,
            )
        )

    out_of_kb_pb = [
        common_pb2.SkillRef(skill_id=sid, name=names.get(sid, sid))
        for sid in report.out_of_kb_skill_ids
    ]

    resp = session_service_pb2.BuildReportResponse(
        session_id=report.session_id,
        overall_score=report.overall_score,
        skill_reports=skill_reports_pb,
        out_of_kb_skills=out_of_kb_pb,
        total_turns=report.total_turns,
    )
    if record is not None:
        resp.record.CopyFrom(
            session_service_pb2.ReportRecord(
                session_id=record.session_id,
                overall_score=record.overall_score,
                jd_fit_score=record.jd_fit_score,
                skill_reports=skill_reports_pb,
                out_of_kb_skills=out_of_kb_pb,
                strengths=list(record.strengths),
                cv_contradictions=list(record.cv_contradictions),
                total_turns=record.total_turns,
                user_advice=record.user_advice,
                recruiter_summary=record.recruiter_summary,
                admin_notes=record.admin_notes,
                disclaimer=record.disclaimer,
                trace=list(record.trace),
            )
        )
    return resp
