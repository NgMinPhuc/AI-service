"""Canonical skill mapping from KB chunk metadata to taxonomy/skills.yaml IDs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ai_service.domain.errors import ValidationError

_TIER_MAP: dict[str, int] = {
    "B": 1,
    "A": 2,
    "C": 3,
}


def tier_to_int(tier: str | int) -> int:
    """Convert KB tier label ('B', 'A', 'C') or integer to SMALLINT DB value (B=1, A=2, C=3)."""
    if isinstance(tier, int):
        return tier
    normalized = tier.strip().upper()
    if normalized in _TIER_MAP:
        return _TIER_MAP[normalized]
    try:
        return int(normalized)
    except ValueError as exc:
        raise ValidationError(f"Unknown chunk tier: {tier!r}") from exc


@dataclass
class SkillMappingReport:
    total_chunks: int = 0
    matched_chunks: int = 0
    unmatched_tier_b: dict[str, int] = field(default_factory=dict)
    unmatched_other: dict[str, int] = field(default_factory=dict)

    @property
    def has_tier_b_errors(self) -> bool:
        return bool(self.unmatched_tier_b)


class SkillMapper:
    """Maps raw chunk `skill` and `secondary_of` values to canonical taxonomy skill IDs."""

    def __init__(
        self,
        canonical_ids: set[str],
        alias_to_id: dict[str, str] | None = None,
    ) -> None:
        self._canonical_ids = {s.strip().lower() for s in canonical_ids if s.strip()}
        self._alias_to_id: dict[str, str] = {}
        if alias_to_id:
            for alias, target in alias_to_id.items():
                self._alias_to_id[alias.strip().lower()] = target.strip().lower()

    @classmethod
    def from_yaml(cls, taxonomy_path: Path) -> SkillMapper:
        raw: Any = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("skills"), list):
            raise ValidationError(f"Invalid skills taxonomy YAML: {taxonomy_path}")

        canonical_ids: set[str] = set()
        alias_to_id: dict[str, str] = {}
        for entry in raw["skills"]:
            if not isinstance(entry, dict):
                continue
            skill_id = str(entry.get("id", "")).strip().lower()
            if not skill_id:
                continue
            canonical_ids.add(skill_id)
            so_tag = str(entry.get("so_tag", "")).strip().lower()
            if so_tag and so_tag != skill_id:
                alias_to_id[so_tag] = skill_id
            aliases = entry.get("aliases") or []
            if isinstance(aliases, list):
                for alias in aliases:
                    norm = str(alias).strip().lower()
                    if norm and norm != skill_id:
                        alias_to_id[norm] = skill_id
        return cls(canonical_ids=canonical_ids, alias_to_id=alias_to_id)

    @property
    def canonical_ids(self) -> frozenset[str]:
        return frozenset(self._canonical_ids)

    def resolve_one(self, raw_skill: str | None) -> str | None:
        if not raw_skill:
            return None
        cleaned = raw_skill.strip().lower()
        if not cleaned or cleaned in ("-", "none", "null"):
            return None
        if cleaned in self._canonical_ids:
            return cleaned
        return self._alias_to_id.get(cleaned)

    def map_chunk_skills(
        self,
        *,
        skill: str | None,
        secondary_of: str | None,
        tier: str | int,
        report: SkillMappingReport | None = None,
    ) -> tuple[str, ...]:
        """Resolve `skill` and `secondary_of` into deduplicated canonical skill IDs."""
        tier_int = tier_to_int(tier)
        is_tier_b = tier_int == 1
        resolved: list[str] = []
        seen: set[str] = set()

        if report is not None:
            report.total_chunks += 1

        for raw in (skill, secondary_of):
            if not raw:
                continue
            cleaned = raw.strip().lower()
            if not cleaned or cleaned in ("-", "none", "null"):
                continue
            canonical = self.resolve_one(cleaned)
            if canonical is not None:
                if canonical not in seen:
                    seen.add(canonical)
                    resolved.append(canonical)
            elif report is not None:
                bucket = report.unmatched_tier_b if is_tier_b else report.unmatched_other
                bucket[cleaned] = bucket.get(cleaned, 0) + 1

        if report is not None and resolved:
            report.matched_chunks += 1

        return tuple(resolved)

    def validate_report(self, report: SkillMappingReport) -> None:
        """Fail if any Tier B chunk had an unmatched skill ID."""
        if report.has_tier_b_errors:
            details = ", ".join(
                f"{k} ({v})" for k, v in sorted(report.unmatched_tier_b.items())
            )
            raise ValidationError(
                f"Unmatched skill IDs found in Tier B chunks: {details}"
            )
