"""Explicit question-group assembly for the standalone batch trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Iterator, Sequence


@dataclass(frozen=True)
class RolloutGroupInput:
    """One condition and its K independent rollout rows."""

    group_id: str
    condition: dict[str, Any]
    rows: tuple[dict[str, Any], ...]


class GroupAssembler:
    """Assemble complete K-sample groups without implicit cross-question mixing."""

    def __init__(self, rollouts_per_group: int):
        if rollouts_per_group < 1:
            raise ValueError("rollouts_per_group must be positive")
        self.rollouts_per_group = int(rollouts_per_group)

    def assemble(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        group_key: str = "group_id",
        condition_keys: Sequence[str] = ("question", "reference"),
        allow_incomplete: bool = False,
    ) -> Iterator[RolloutGroupInput]:
        pending: dict[str, list[dict[str, Any]]] = {}
        conditions: dict[str, dict[str, Any]] = {}
        for index, row in enumerate(rows):
            if group_key not in row:
                raise KeyError(f"row {index} is missing group key {group_key!r}")
            group_id = str(row[group_key])
            condition = {key: row.get(key) for key in condition_keys if key in row}
            existing = conditions.setdefault(group_id, condition)
            if existing != condition:
                raise ValueError(f"condition changed within group {group_id!r}")
            bucket = pending.setdefault(group_id, [])
            bucket.append(row)
            if len(bucket) == self.rollouts_per_group:
                yield RolloutGroupInput(group_id, existing, tuple(bucket))
                del pending[group_id]
                del conditions[group_id]
            elif len(bucket) > self.rollouts_per_group:
                raise ValueError(f"group {group_id!r} contains more than K={self.rollouts_per_group} rows")
        if pending and not allow_incomplete:
            incomplete = {group: len(bucket) for group, bucket in pending.items()}
            raise ValueError(f"incomplete rollout groups: {incomplete}")
        if allow_incomplete:
            for group_id, bucket in pending.items():
                yield RolloutGroupInput(group_id, conditions[group_id], tuple(bucket))
