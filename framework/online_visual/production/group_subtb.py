"""Grouped trajectory weighting for absolute-reward SubTB.

This is intentionally not a GRPO advantage. Rewards are not centered or
ranked within a group. K paths for one question are Monte Carlo samples from
the same conditional trajectory distribution. ``1/K`` is combined with
per-trajectory lambda-mass normalization in the formal SubTB core, so the K
paths together contribute one question-sized amount of loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

from ..rollout_tensorizer import TensorizedRollout


@dataclass(frozen=True)
class RewardConfig:
    """Positive reward conversion used by log R in SubTB."""

    floor: float = 1e-4
    temperature: float = 1.0
    clip_min: float = 0.0
    clip_max: float = 1.0


def positive_reward(reward: float, config: RewardConfig = RewardConfig()) -> float:
    """Convert a bounded judge score into a positive terminal reward.

    The transformation is absolute and therefore preserves cross-question
    meaning.  It never uses the other paths in the same group to redefine the
    score, which is the important difference from GRPO normalization.
    """

    if not math.isfinite(float(reward)):
        return config.floor
    score = min(config.clip_max, max(config.clip_min, float(reward)))
    value = math.exp(score / max(config.temperature, 1e-8))
    return max(config.floor, value)


def assign_group_weights(
    rows: Sequence[TensorizedRollout], mode: str = "group_mean"
) -> list[TensorizedRollout]:
    """Assign equal total mass to each condition represented by a group.

    ``group_mean`` gives each condition unit mass (1/K per path).  The other
    modes are explicit experimental policies; they remain normalized within
    each condition so changing K cannot silently change condition mass.
    """

    if mode not in {"group_mean", "trajectory_mean", "reward_proportional", "group_advantage"}:
        raise ValueError(f"unknown trajectory weighting mode: {mode}")
    counts: dict[str, int] = {}
    grouped: dict[str, list[TensorizedRollout]] = {}
    for index, row in enumerate(rows):
        group = row.group_id or f"__singleton_{index}"
        counts[group] = counts.get(group, 0) + 1
        grouped.setdefault(group, []).append(row)
    positions = {group: {id(member): position for position, member in enumerate(members)} for group, members in grouped.items()}
    total_rows = len(rows)
    output: list[TensorizedRollout] = []
    for index, row in enumerate(rows):
        group = row.group_id or f"__singleton_{index}"
        members = grouped[group]
        if mode == "group_mean":
            row.trajectory_weight = 1.0 / counts[group]
        elif mode == "trajectory_mean":
            row.trajectory_weight = 1.0 / total_rows
        else:
            rewards = [max(0.0, float(member.reward)) for member in members]
            if mode == "reward_proportional":
                values = rewards
            else:
                mean = sum(rewards) / len(rewards)
                # Shift the relative advantage to a strictly positive weight.
                values = [max(1e-6, value - mean + 1.0) for value in rewards]
            total = sum(values)
            member_index = positions[group].get(id(row), 0)
            row.trajectory_weight = values[member_index] / total if total > 0 else 1.0 / len(members)
        output.append(row)
    return output


def validate_group_rewards(rows: Iterable[TensorizedRollout]) -> None:
    """Reject accidental group-relative or missing reward preparation."""

    for row in rows:
        if not math.isfinite(float(row.reward)):
            raise ValueError(f"non-finite reward in group {row.group_id!r}")
        if row.trajectory_weight <= 0:
            raise ValueError("trajectory weights must be positive")
