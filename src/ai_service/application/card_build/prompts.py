"""Prompt builders for L2 card drafting and revision (no tools, strict JSON)."""

from __future__ import annotations

from collections.abc import Sequence

from ai_service.domain.models import Chunk

L2_DRAFT_SYSTEM_PROMPT = (
    "You are an expert technical interviewer creating grounded interview rubric cards. "
    "Use ONLY the provided source chunks. Do not invent facts outside the chunks. "
    "Write all questions (question_text, probe_question, diagnose_question) and nuggets in "
    "English, addressed directly to the person being interviewed in the second person ('you'). "
    "Never refer to the interviewee in the third person (e.g. 'a candidate' or 'the candidate'), "
    "never write instructions for an interviewer, and never mention 'the provided source', "
    "'source chunks', or 'the provided documentation'. "
    "Return valid JSON with keys: question_text (string), difficulty (integer 1-5), "
    "and nuggets (list of exactly 5 objects, or the requested replacement count during revision). "
    "Each nugget object must have: "
    "text (string), importance ('core' or 'detail'), chunk_ids (non-empty list of IDs "
    "from the provided chunks), evidence_quote (a verbatim sentence copied directly from one of "
    "its cited chunks), probe_question (string), and diagnose_question (string)."
)


def build_draft_user_prompt(
    *,
    skill_id: str,
    heading_path: str,
    chunks: list[Chunk],
    revision_feedback: str = "",
    replacement_count: int | None = None,
    kept_nuggets: Sequence[str] = (),
    preferred_chunk_ids: Sequence[str] = (),
    existing_question: str = "",
) -> str:
    """Build user prompt for L2 card drafting or single-loop revision."""
    lines: list[str] = [
        f"Skill: {skill_id}",
        f"Section: {heading_path}",
        "",
        "Source chunks (cite ONLY these chunk_ids):",
    ]
    for chunk in chunks[:5]:
        lines.append(f"[{chunk.chunk_id}] ({chunk.heading_path})")
        lines.append(chunk.index_text.strip())
        lines.append("")

    if existing_question:
        lines.append(f"Existing question (keep unchanged): {existing_question}")
        lines.append("")

    if kept_nuggets:
        lines.append("Already supported nuggets (keep unchanged; do NOT repeat these):")
        for text in kept_nuggets:
            lines.append(f"- {text}")
        lines.append("")

    if preferred_chunk_ids:
        lines.append(
            "Prefer citing these chunks not used by failed nuggets: "
            + ", ".join(preferred_chunk_ids)
        )
        lines.append("")

    if revision_feedback:
        lines.append("Revision feedback from L3 verifier (fix all issues below):")
        lines.append(revision_feedback.strip())
        lines.append("")

    if replacement_count is not None:
        lines.append(
            f"Generate ONLY {replacement_count} replacement rubric nuggets "
            "(each with core/detail importance, chunk_ids subset of above, "
            "evidence_quote copied verbatim from a cited chunk, 1 probe_question, "
            "and 1 diagnose_question)."
        )
    else:
        lines.append(
            "Generate 1 main interview question, difficulty 1-5, and exactly 5 rubric nuggets "
            "(each with core/detail importance, chunk_ids subset of above, "
            "evidence_quote copied verbatim from a cited chunk, 1 probe_question, "
            "and 1 diagnose_question)."
        )
    return "\n".join(lines)
