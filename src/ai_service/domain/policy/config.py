"""Configurable policy constants (initial defaults from docs/ai/POLICY.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ai_service.domain.policy.models import SkillLevel


def _default_difficulty_ranges() -> dict[SkillLevel, tuple[int, int]]:
    return {
        SkillLevel.JUNIOR: (1, 2),
        SkillLevel.MID: (2, 4),
        SkillLevel.SENIOR: (3, 5),
        SkillLevel.UNSPECIFIED: (1, 5),
    }


@dataclass(frozen=True)
class PolicyConfig:
    """All tunable policy hyperparameters (no hard-coded magic numbers)."""

    schema_version: int = 1
    core_weight: float = 1.0
    detail_weight: float = 0.5
    contradicted_multiplier: float = 1.5
    prior_claimed: tuple[float, float] = (2.0, 1.0)
    prior_unclaimed: tuple[float, float] = (1.0, 1.0)
    variance_threshold: float = 0.01
    max_turns_per_skill: int = 4
    short_session_max_turns: int = 7
    short_session_min_turns_per_skill: int = 2
    default_max_turns: int = 15
    max_consecutive_guard_blocks: int = 2
    ci_level: float = 0.95
    difficulty_ranges: dict[SkillLevel, tuple[int, int]] = field(
        default_factory=_default_difficulty_ranges
    )

    def difficulty_range(self, level: SkillLevel) -> tuple[int, int]:
        return self.difficulty_ranges.get(level, (1, 5))
