"""Session report builder using scipy.stats.beta.ppf (POLICY.md §4)."""

from __future__ import annotations

from collections.abc import Mapping

from scipy.stats import beta as beta_dist

from ai_service.domain.policy import (
    BetaParams,
    NuggetLabel,
    PolicyConfig,
    SessionReportData,
    SessionState,
    SkillReportData,
    SkillScore,
)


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
        if skill_state is None:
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
