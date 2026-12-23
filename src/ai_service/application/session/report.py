"""Session report builder (POLICY.md §4) + 3-view ReportRecord (ADR-0007)."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic import ValidationError as PydanticValidationError
from scipy.stats import beta as beta_dist

from ai_service.application.session.prompts.report_prompt import (
    REPORT_SYSTEM_PROMPT,
    build_report_user_prompt,
)
from ai_service.domain.errors import ExternalServiceError
from ai_service.domain.models import DEFAULT_REPORT_DISCLAIMER, ReportRecord, TurnCost
from ai_service.domain.policy import (
    BetaParams,
    NuggetLabel,
    PolicyConfig,
    SessionReportData,
    SessionState,
    SkillReportData,
    SkillScore,
)
from ai_service.domain.ports import LLMClient

DEFAULT_REPORT_MODEL_ID = "global.anthropic.claude-haiku-4-5-20251001-v1:0"
DEFAULT_REPORT_MAX_TOKENS = 1024
STRENGTH_SCORE_THRESHOLD = 0.70
CV_CONTRADICTION_SCORE_THRESHOLD = 0.40
NO_TURNS_USER_ADVICE = (
    "No interview questions were answered in this session, so no skill assessment "
    "or study recommendations could be generated."
)
NO_TURNS_RECRUITER_SUMMARY = (
    "No interview questions were answered in this session. "
    "Insufficient evidence to evaluate candidate skills."
)
NO_TURNS_ADMIN_NOTES = (
    "Session ended with 0 answered turns; no skills were assessed and no LLM report was generated."
)


class ReportNarratives(BaseModel):
    """Pydantic schema for the 3-view narrative JSON returned by Claude (L5)."""

    model_config = ConfigDict(extra="forbid")

    user_advice: str = Field(min_length=1, max_length=1200)
    recruiter_summary: str = Field(min_length=1, max_length=1000)
    admin_notes: str = Field(min_length=1, max_length=800)

    @field_validator("user_advice", "recruiter_summary", "admin_notes", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        return value


def compute_skill_score(
    beta: BetaParams,
    *,
    ci_level: float = 0.95,
) -> SkillScore:
    """Compute Beta posterior mean and equal-tailed credible interval via scipy."""
    tail = (1.0 - ci_level) / 2.0
    ci_lower = float(beta_dist.ppf(tail, beta.alpha, beta.beta))
    ci_upper = float(beta_dist.ppf(1.0 - tail, beta.alpha, beta.beta))
    return SkillScore(
        mean=beta.mean,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        alpha=beta.alpha,
        beta=beta.beta,
    )


def build_report(
    state: SessionState,
    *,
    config: PolicyConfig | None = None,
    skill_names: Mapping[str, str] | None = None,
) -> SessionReportData:
    """Build the final structured report for a session (POLICY.md §4).

    - Per skill: Beta mean + 95% CI, nugget evidences with quotes,
      study_chunk_ids = chunks from missing/contradicted nuggets + state study_chunk_ids.
    - overall_score = JD-weight-averaged mean across in-KB skills.
    - Lists out_of_kb_skill_ids.
    """
    cfg = config or PolicyConfig()
    names = skill_names or {}
    jd_weights = {s.skill_id: s.weight for s in state.profile.jd_skills}

    skill_reports: list[SkillReportData] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for skill_id in state.skill_queue:
        skill_state = state.skill_states.get(skill_id)
        if skill_state is None or skill_state.turns_asked == 0:
            continue

        score = compute_skill_score(skill_state.beta, ci_level=cfg.ci_level)

        # Deduplicated study chunks: missing/contradicted nugget chunks + out_of_evidence chunks.
        study_seen: set[str] = set()
        study_chunks: list[str] = []
        for ev in skill_state.evidences:
            if ev.label in (NuggetLabel.MISSING, NuggetLabel.CONTRADICTED):
                for cid in ev.chunk_ids:
                    if cid and cid not in study_seen:
                        study_seen.add(cid)
                        study_chunks.append(cid)
        for cid in skill_state.study_chunk_ids:
            if cid and cid not in study_seen:
                study_seen.add(cid)
                study_chunks.append(cid)

        skill_reports.append(
            SkillReportData(
                skill_id=skill_id,
                skill_name=names.get(skill_id, skill_id),
                score=score,
                nuggets=skill_state.evidences,
                study_chunk_ids=tuple(study_chunks),
                turns_asked=skill_state.turns_asked,
            )
        )

        w = jd_weights.get(skill_id, 1.0)
        if w > 0.0:
            weighted_sum += w * score.mean
            total_weight += w

    overall_score = (weighted_sum / total_weight) if total_weight > 0.0 else 0.0
    return SessionReportData(
        session_id=state.session_id,
        overall_score=overall_score,
        skill_reports=tuple(skill_reports),
        out_of_kb_skill_ids=state.out_of_kb_skill_ids,
        total_turns=state.total_turns,
    )


def _compute_jd_fit_score(
    state: SessionState,
    report: SessionReportData,
) -> float:
    """Compute JD fit score as weighted average over JD-required skills."""
    if not state.profile.jd_skills:
        return report.overall_score
    scores_by_skill = {sr.skill_id: sr.score.mean for sr in report.skill_reports}
    weighted_sum = 0.0
    total_weight = 0.0
    for jd_skill in state.profile.jd_skills:
        if jd_skill.weight <= 0.0:
            continue
        total_weight += jd_skill.weight
        weighted_sum += jd_skill.weight * scores_by_skill.get(jd_skill.skill_id, 0.0)
    return (weighted_sum / total_weight) if total_weight > 0.0 else report.overall_score


def _extract_strengths(
    report: SessionReportData,
    *,
    threshold: float = STRENGTH_SCORE_THRESHOLD,
) -> tuple[str, ...]:
    """Return skill names whose posterior mean meets or exceeds the strength threshold."""
    strong = sorted(
        (sr for sr in report.skill_reports if sr.score.mean >= threshold),
        key=lambda sr: sr.score.mean,
        reverse=True,
    )
    return tuple(sr.skill_name for sr in strong)


def _extract_cv_contradictions(
    state: SessionState,
    report: SessionReportData,
) -> tuple[str, ...]:
    """Identify skills claimed on CV that showed contradicted nuggets or very low mastery."""
    cv_skills = set(state.profile.cv_skill_ids)
    contradictions: list[str] = []
    for sr in report.skill_reports:
        if sr.skill_id not in cv_skills:
            continue
        contradicted_count = sum(1 for ev in sr.nuggets if ev.label == NuggetLabel.CONTRADICTED)
        if contradicted_count > 0:
            contradictions.append(
                f"{sr.skill_name}: {contradicted_count} contradicted concept(s) vs CV claim"
            )
        elif sr.turns_asked > 0 and sr.score.mean < CV_CONTRADICTION_SCORE_THRESHOLD:
            contradictions.append(
                f"{sr.skill_name}: low demonstrated score ({sr.score.mean:.2f}) vs CV claim"
            )
    return tuple(contradictions)


def _build_skill_summaries(report: SessionReportData) -> list[dict[str, Any]]:
    """Build non-PII, quote-free skill summaries for the L5 report prompt."""
    summaries: list[dict[str, Any]] = []
    for sr in report.skill_reports:
        missing = [ev.nugget_text for ev in sr.nuggets if ev.label == NuggetLabel.MISSING]
        contradicted = [ev.nugget_text for ev in sr.nuggets if ev.label == NuggetLabel.CONTRADICTED]
        covered_count = sum(1 for ev in sr.nuggets if ev.label == NuggetLabel.COVERED)
        summaries.append(
            {
                "skill_id": sr.skill_id,
                "skill_name": sr.skill_name,
                "score_mean": round(sr.score.mean, 4),
                "turns_asked": sr.turns_asked,
                "covered_count": covered_count,
                "missing_concepts": missing[:5],
                "contradicted_concepts": contradicted[:5],
            }
        )
    return summaries


def _merge_costs(first: TurnCost, second: TurnCost) -> TurnCost:
    return TurnCost(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        estimated_cost_usd=first.estimated_cost_usd + second.estimated_cost_usd,
        latency_ms=first.latency_ms + second.latency_ms,
        model_id=second.model_id or first.model_id,
    )


async def build_report_record(
    state: SessionState,
    *,
    llm_client: LLMClient | None = None,
    model_id: str = DEFAULT_REPORT_MODEL_ID,
    max_tokens: int = DEFAULT_REPORT_MAX_TOKENS,
    config: PolicyConfig | None = None,
    skill_names: Mapping[str, str] | None = None,
    trace: tuple[str, ...] = (),
) -> tuple[SessionReportData, ReportRecord, TurnCost]:
    """Build deterministic report metrics + 3-view narratives in a single LLM call (L5, ADR-0007).

    Validates the LLM JSON output with Pydantic (`ReportNarratives`); retries at most once on
    schema validation failure. `trace` defaults to empty in workflow mode.
    """
    report = build_report(state, config=config, skill_names=skill_names)
    jd_fit_score = _compute_jd_fit_score(state, report)
    strengths = _extract_strengths(report)
    cv_contradictions = _extract_cv_contradictions(state, report)

    total_cost = TurnCost(model_id=model_id)
    user_advice = ""
    recruiter_summary = ""
    admin_notes = ""

    if report.total_turns == 0 or not report.skill_reports:
        user_advice = NO_TURNS_USER_ADVICE
        recruiter_summary = NO_TURNS_RECRUITER_SUMMARY
        admin_notes = NO_TURNS_ADMIN_NOTES
    elif llm_client is not None:
        user_prompt = build_report_user_prompt(
            session_id=report.session_id,
            overall_score=report.overall_score,
            jd_fit_score=jd_fit_score,
            total_turns=report.total_turns,
            skill_summaries=_build_skill_summaries(report),
            strengths=strengths,
            cv_contradictions=cv_contradictions,
            out_of_kb_skills=report.out_of_kb_skill_ids,
        )
        narratives: ReportNarratives | None = None
        last_error: Exception | None = None

        for attempt in range(2):
            prompt = (
                user_prompt
                if attempt == 0
                else (
                    f"{user_prompt}\n\n"
                    "Previous output failed schema validation. Return ONLY valid JSON with "
                    "non-empty string keys: user_advice, recruiter_summary, admin_notes."
                )
            )
            if "usage_kind" in inspect.signature(llm_client.generate_json).parameters:
                raw, cost = await llm_client.generate_json(
                    system_prompt=REPORT_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model_id=model_id,
                    max_tokens=max_tokens,
                    usage_kind="L5",
                )
            else:
                raw, cost = await llm_client.generate_json(
                    system_prompt=REPORT_SYSTEM_PROMPT,
                    user_prompt=prompt,
                    model_id=model_id,
                    max_tokens=max_tokens,
                )
            total_cost = _merge_costs(total_cost, cost)
            try:
                narratives = ReportNarratives.model_validate(raw)
                break
            except PydanticValidationError as exc:
                last_error = exc

        if narratives is None:
            raise ExternalServiceError(
                f"Report narrative generation failed schema validation after retry: {last_error}"
            ) from last_error

        user_advice = narratives.user_advice
        recruiter_summary = narratives.recruiter_summary
        admin_notes = narratives.admin_notes

    record = ReportRecord(
        session_id=report.session_id,
        overall_score=report.overall_score,
        jd_fit_score=jd_fit_score,
        total_turns=report.total_turns,
        out_of_kb_skill_ids=report.out_of_kb_skill_ids,
        strengths=strengths,
        cv_contradictions=cv_contradictions,
        user_advice=user_advice,
        recruiter_summary=recruiter_summary,
        admin_notes=admin_notes,
        disclaimer=DEFAULT_REPORT_DISCLAIMER,
        trace=trace,
    )
    return report, record, total_cost
