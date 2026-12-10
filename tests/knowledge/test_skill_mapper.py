"""Tests for SkillMapper against taxonomy/skills.yaml and Tier B validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_service.application.knowledge.skill_mapper import (
    SkillMapper,
    SkillMappingReport,
    tier_to_int,
)
from ai_service.domain.errors import ValidationError

TAXONOMY_PATH = Path(__file__).resolve().parents[2] / "taxonomy" / "skills.yaml"


def test_tier_to_int_conversions() -> None:
    assert tier_to_int("B") == 1
    assert tier_to_int("b") == 1
    assert tier_to_int("A") == 2
    assert tier_to_int("C") == 3
    assert tier_to_int(1) == 1
    with pytest.raises(ValidationError):
        tier_to_int("Z")


def test_skill_mapper_loads_real_taxonomy() -> None:
    mapper = SkillMapper.from_yaml(TAXONOMY_PATH)
    assert len(mapper.canonical_ids) >= 200
    assert "python" in mapper.canonical_ids
    assert "airflow" in mapper.canonical_ids


def test_skill_mapper_maps_primary_and_secondary_deduped() -> None:
    mapper = SkillMapper(
        canonical_ids={"python", "airflow", "postgresql"},
        alias_to_id={"postgres": "postgresql"},
    )
    report = SkillMappingReport()

    skills = mapper.map_chunk_skills(
        skill="postgres",
        secondary_of="python",
        tier="B",
        report=report,
    )
    assert skills == ("postgresql", "python")
    assert report.total_chunks == 1
    assert report.matched_chunks == 1
    assert not report.has_tier_b_errors

    # Dash or duplicate secondary_of is ignored
    skills2 = mapper.map_chunk_skills(
        skill="airflow",
        secondary_of="-",
        tier="B",
        report=report,
    )
    assert skills2 == ("airflow",)
    mapper.validate_report(report)


def test_skill_mapper_fails_on_unmatched_tier_b_but_allows_tier_a() -> None:
    mapper = SkillMapper(canonical_ids={"python"})
    report = SkillMappingReport()

    # Tier A unmatched is recorded in unmatched_other and does NOT fail validation
    mapper.map_chunk_skills(skill="unknown-tool", secondary_of="-", tier="A", report=report)
    assert report.unmatched_other == {"unknown-tool": 1}
    mapper.validate_report(report)

    # Tier B unmatched MUST fail validation
    mapper.map_chunk_skills(skill="bogus-skill", secondary_of="-", tier="B", report=report)
    assert report.unmatched_tier_b == {"bogus-skill": 1}
    with pytest.raises(ValidationError, match="bogus-skill"):
        mapper.validate_report(report)
