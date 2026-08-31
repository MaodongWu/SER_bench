"""Durable grouped on-policy trajectory buffer."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass
class RolloutGroup:
    """K trajectories sampled for one question/condition."""

    group_id: str
    condition: dict[str, Any]
    trajectories: list[dict[str, Any]] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.trajectories)


class TrajectoryBuffer:
    """Append-only JSONL buffer with explicit group boundaries.

    The buffer is a short-lived on-policy staging area: after one SubTB update
    its rows must be retired and must not be reused as fresh policy samples.
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.groups: dict[str, RolloutGroup] = {}
        if self.path and self.path.exists():
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            value = json.loads(line)
            group = self.groups.setdefault(
                value["group_id"],
                RolloutGroup(value["group_id"], value.get("condition", {})),
            )
            group.trajectories.append(value["trajectory"])

    def append(self, group_id: str, condition: dict[str, Any], trajectory: dict[str, Any]) -> None:
        group = self.groups.setdefault(group_id, RolloutGroup(group_id, condition))
        group.trajectories.append(trajectory)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"group_id": group_id, "condition": condition, "trajectory": trajectory}, ensure_ascii=False) + "\n")

    def append_result(self, group_id: str, condition: dict[str, Any], result: Any) -> None:
        """Append a canonical ``RolloutResult`` without inventing a schema."""
        trajectory = result.trajectory.to_dict() if hasattr(result.trajectory, "to_dict") else dict(result.trajectory)
        self.append(group_id, condition, trajectory)

    def append_results(self, group_id: str, condition: dict[str, Any], results: Sequence[Any]) -> None:
        """Append one complete on-policy group in stable sampling order."""
        for result in results:
            self.append_result(group_id, condition, result)

    def complete_groups(self, rollout_count: int) -> list[RolloutGroup]:
        if rollout_count < 1:
            raise ValueError("rollout_count must be positive")
        return [group for group in self.groups.values() if group.size >= rollout_count]

    def retire(self, group_ids: Iterable[str]) -> None:
        for group_id in group_ids:
            self.groups.pop(group_id, None)
