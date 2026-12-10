"""Prompt builders for L2 card drafting and revision (no tools, strict JSON)."""

from __future__ import annotations

from ai_service.domain.models import Chunk

L2_DRAFT_SYSTEM_PROMPT = (
    "You are an expert technical interviewer creating grounded interview rubric cards. "
    "Use ONLY the provided source chunks. Do not invent facts outside the chunks. "
    "Return valid JSON with keys: question_text (string), difficulty (integer 1-5), "
    "and nuggets (list of 3 to 5 objects). Each nugget object must have: "
    "text (string), importance ('core' or 'detail'), chunk_ids (non-empty list of IDs "
    "from the provided chunks), probe_question (string), and diagnose_question (string)."
)


def build_draft_user_prompt(
    *,
    skill_id: str,
    heading_path: str,
    chunks: list[Chunk],
    revision_feedback: str = "",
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

    if revision_feedback:
        lines.append("Revision feedback from L3 verifier (fix all issues below):")
        lines.append(revision_feedback.strip())
        lines.append("")

    lines.append(
        "Generate 1 main interview question, difficulty 1-5, and 3-5 rubric nuggets "
        "(each with core/detail importance, chunk_ids subset of above, 1 probe_question, "
        "and 1 diagnose_question)."
    )
    return "\n".join(lines)
