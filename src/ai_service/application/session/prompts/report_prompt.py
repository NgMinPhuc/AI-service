"""Prompt builder for BuildReport 3-view narrative generation (L5, ADR-0007)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

REPORT_SYSTEM_PROMPT = """You are an IT technical interview report writer.
Given structured, policy-computed session metrics, return ONLY a valid JSON object
with exactly these three string fields:
- "user_advice": Concise, actionable practice advice for the candidate (2-4 sentences, <= 120 words)
  referencing skill scores, strengths, and missing/contradicted concepts to review.
- "recruiter_summary": Concise neutral summary for a recruiter (2-3 sentences, <= 100 words)
  using ONLY skill scores, JD fit score, and strengths.
  STRICT RULE: NEVER mention, quote, or paraphrase candidate answers, CV rewrite advice,
  or internal session trace.
- "admin_notes": Brief operational note for platform admins (1-3 sentences, <= 80 words)
  covering turn count, out-of-KB skills, and any CV contradictions.

Return strictly JSON matching:
{"user_advice": "...", "recruiter_summary": "...", "admin_notes": "..."}
with no markdown fences or extra keys."""


def build_report_user_prompt(
    *,
    session_id: str,
    overall_score: float,
    jd_fit_score: float,
    total_turns: int,
    skill_summaries: Sequence[dict[str, Any]],
    strengths: Sequence[str],
    cv_contradictions: Sequence[str],
    out_of_kb_skills: Sequence[str],
) -> str:
    """Build the user prompt from deterministic code/policy metrics (never raw answer quotes)."""
    payload = {
        "session_id": session_id,
        "overall_score": round(overall_score, 4),
        "jd_fit_score": round(jd_fit_score, 4),
        "total_turns": total_turns,
        "skills": list(skill_summaries),
        "strengths": list(strengths),
        "cv_contradictions": list(cv_contradictions),
        "out_of_kb_skills": list(out_of_kb_skills),
    }
    return (
        "Generate the three-view report narratives from this policy-computed session summary:\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )
