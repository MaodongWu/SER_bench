"""Independent coordinator for vLLM batch rollout and SubTB updates."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Sequence

from ..batch_rollout import BatchOnlineVisualRollout, BatchRolloutItem
from .batch_subtb_bridge import BatchSubTBBridge, BatchSubTBUpdate


@dataclass(frozen=True)
class BatchCoordinatorStats:
    groups: int
    rollouts: int
    updates: int
    optimizer_steps: int = 0
    recompute_batches: int = 0
    recompute_requests: int = 0
    rollout_seconds: float = 0.0
    action_generation_seconds: float = 0.0
    stage2_generation_seconds: float = 0.0
    action_batch_size: int = 0
    stage2_batch_size: int = 0


class BatchRolloutCoordinator:
    """Run complete grouped batch updates without changing the legacy trainer."""

    def __init__(self, rollout: BatchOnlineVisualRollout, bridge: BatchSubTBBridge):
        self.rollout = rollout
        self.bridge = bridge

    def run_groups(
        self,
        groups: Sequence[tuple[str, dict[str, Any], Sequence[dict[str, Any]]]],
        *,
        gradient_sync: Any | None = None,
        on_update: Callable[[BatchSubTBUpdate], None] | None = None,
    ) -> tuple[list[BatchSubTBUpdate], BatchCoordinatorStats]:
        """Generate each complete group in batch, then perform one update/group.

        Each row must contain ``id``, ``image`` and ``question`` as required by
        ``BatchOnlineVisualRollout``.  Group boundaries are explicit so K
        samples for one condition cannot accidentally mix with another.
        """
        updates: list[BatchSubTBUpdate] = []
        rollout_count = 0
        rollout_seconds = action_seconds = stage2_seconds = 0.0
        action_batch_size = stage2_batch_size = 0
        recompute_before = int(getattr(self.bridge, "recompute_requests", 0))
        batches_before = int(getattr(self.bridge, "recompute_batches", 0))
        for group_id, condition, rows in groups:
            started = time.perf_counter()
            items: list[BatchRolloutItem] = list(self.rollout.run_batch(rows))
            rollout_seconds += time.perf_counter() - started
            action_seconds += float(getattr(self.rollout, "last_action_generation_seconds", 0.0))
            stage2_seconds += float(getattr(self.rollout, "last_stage2_generation_seconds", 0.0))
            action_batch_size = max(action_batch_size, int(getattr(self.rollout, "last_action_batch_size", 0)))
            stage2_batch_size = max(stage2_batch_size, int(getattr(self.rollout, "last_stage2_batch_size", 0)))
            if not items:
                continue
            update = self.bridge.update_group(group_id, condition, items, gradient_sync=gradient_sync)
            updates.append(update)
            rollout_count += len(items)
            if on_update is not None:
                on_update(update)
        return updates, BatchCoordinatorStats(
            len(updates), rollout_count, len(updates), sum(u.optimizer_steps for u in updates),
            int(getattr(self.bridge, "recompute_batches", 0)) - batches_before,
            int(getattr(self.bridge, "recompute_requests", 0)) - recompute_before,
            rollout_seconds, action_seconds, stage2_seconds, action_batch_size, stage2_batch_size,
        )

    def run_groups_batched(
        self,
        groups: Sequence[tuple[str, dict[str, Any], Sequence[dict[str, Any]]]],
        *,
        gradient_sync: Any | None = None,
        on_update: Callable[[BatchSubTBUpdate], None] | None = None,
    ) -> tuple[list[BatchSubTBUpdate], BatchCoordinatorStats]:
        """Generate all groups in one vLLM batch, then update per group.

        Action and stage-2 requests from different questions share the same
        ``run_batch`` call. Group boundaries are reconstructed by explicit row
        ids before SubTB updates, so cross-question reward weighting cannot
        occur accidentally.
        """
        if not groups:
            return [], BatchCoordinatorStats(0, 0, 0)
        flattened: list[dict[str, Any]] = []
        owners: dict[str, tuple[str, dict[str, Any]]] = {}
        for group_id, condition, rows in groups:
            for row in rows:
                request_id = str(row["id"])
                if request_id in owners:
                    raise ValueError(f"duplicate rollout id across groups: {request_id}")
                flattened.append(row)
                owners[request_id] = (str(group_id), condition)
        rollout_started = time.perf_counter()
        items = self.rollout.run_batch(flattened)
        rollout_seconds = time.perf_counter() - rollout_started
        if len(items) != len(flattened):
            raise RuntimeError("cross-group batch rollout returned an unexpected item count")
        grouped: dict[str, list[BatchRolloutItem]] = {str(group_id): [] for group_id, _, _ in groups}
        conditions = {str(group_id): condition for group_id, condition, _ in groups}
        for item in items:
            owner = owners.get(item.request_id)
            if owner is None:
                raise RuntimeError(f"batch rollout returned unknown request id: {item.request_id}")
            grouped[owner[0]].append(item)
        bridge_groups = [(str(group_id), conditions[str(group_id)], grouped[str(group_id)]) for group_id, _, _ in groups if grouped[str(group_id)]]
        updates = self.bridge.update_groups_batched(bridge_groups, gradient_sync=gradient_sync)
        total_rollouts = sum(update.rollout_count for update in updates)
        if on_update is not None:
            for update in updates:
                on_update(update)
        return updates, BatchCoordinatorStats(len(updates), total_rollouts, len(updates), sum(u.optimizer_steps for u in updates), self.bridge.recompute_batches, int(getattr(self.bridge, "recompute_requests", 0)), rollout_seconds, float(getattr(self.rollout, "last_action_generation_seconds", 0.0)), float(getattr(self.rollout, "last_stage2_generation_seconds", 0.0)), int(getattr(self.rollout, "last_action_batch_size", 0)), int(getattr(self.rollout, "last_stage2_batch_size", 0)))
