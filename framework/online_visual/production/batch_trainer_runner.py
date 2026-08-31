"""Standalone runner for grouped vLLM rollout/SubTB updates.

The legacy HF trainer remains untouched.  A production launcher can provide a
group iterator backed by a dataset/Ray worker, while this runner owns only the
stable orchestration contract.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Iterable, Sequence

from .batch_coordinator import BatchCoordinatorStats, BatchRolloutCoordinator


@dataclass(frozen=True)
class BatchTrainingReport:
    groups_seen: int
    groups_updated: int
    rollouts: int
    updates: int
    elapsed_seconds: float = 0.0
    rollouts_per_second: float = 0.0
    updates_per_second: float = 0.0
    optimizer_steps: int = 0
    recompute_batches: int = 0
    recompute_requests: int = 0
    tensorize_recompute_seconds: float = 0.0
    subtb_update_seconds: float = 0.0
    rollout_seconds: float = 0.0
    action_generation_seconds: float = 0.0
    stage2_generation_seconds: float = 0.0
    action_batch_size: int = 0
    stage2_batch_size: int = 0
    excluded_rollouts: int = 0
    valid_rollouts: int = 0
    unique_recompute_requests: int = 0
    recompute_chunks: int = 0


class BatchTrainerRunner:
    """Consume explicit groups and delegate updates to the new coordinator."""

    def __init__(self, coordinator: BatchRolloutCoordinator):
        self.coordinator = coordinator

    def run(
        self,
        groups: Iterable[tuple[str, dict[str, Any], Sequence[dict[str, Any]]]],
        *,
        max_groups: int | None = None,
        gradient_sync: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
    ) -> BatchTrainingReport:
        if max_groups is not None and max_groups < 1:
            raise ValueError("max_groups must be positive when provided")
        seen = updated = rollouts = updates = 0
        optimizer_steps = recompute_batches = recompute_requests = 0
        tensorize_seconds = subtb_seconds = rollout_seconds = 0.0
        action_seconds = stage2_seconds = 0.0
        action_batch_size = stage2_batch_size = 0
        started = time.perf_counter()
        for group in groups:
            if max_groups is not None and seen >= max_groups:
                break
            seen += 1
            result, stats = self.coordinator.run_groups(
                [group], gradient_sync=gradient_sync, on_update=on_update
            )
            updated += stats.groups
            rollouts += stats.rollouts
            updates += stats.updates
            optimizer_steps += int(getattr(stats, "optimizer_steps", stats.updates))
            recompute_batches += int(getattr(stats, "recompute_batches", 0))
            recompute_requests += int(getattr(stats, "recompute_requests", 0))
            bridge = getattr(self.coordinator, "bridge", None)
            tensorize_seconds += float(getattr(bridge, "last_tensorize_recompute_seconds", 0.0))
            subtb_seconds += float(getattr(bridge, "last_subtb_update_seconds", 0.0))
            rollout_seconds += float(getattr(stats, "rollout_seconds", 0.0))
            action_seconds += float(getattr(stats, "action_generation_seconds", 0.0))
            stage2_seconds += float(getattr(stats, "stage2_generation_seconds", 0.0))
            action_batch_size = max(action_batch_size, int(getattr(stats, "action_batch_size", 0)))
            stage2_batch_size = max(stage2_batch_size, int(getattr(stats, "stage2_batch_size", 0)))
        elapsed = max(time.perf_counter() - started, 1e-9)
        return BatchTrainingReport(
            seen, updated, rollouts, updates, elapsed,
            rollouts / elapsed, updates / elapsed, optimizer_steps,
            recompute_batches, recompute_requests, tensorize_seconds,
            subtb_seconds, rollout_seconds, action_seconds, stage2_seconds,
            action_batch_size, stage2_batch_size,
            int(getattr(getattr(self.coordinator, "bridge", None), "last_excluded_rollouts", 0)),
            int(getattr(getattr(self.coordinator, "bridge", None), "last_valid_rollouts", rollouts)),
            int(getattr(getattr(self.coordinator, "bridge", None), "last_unique_recompute_requests", 0)),
            int(getattr(getattr(self.coordinator, "bridge", None), "last_recompute_chunks", 0)),
        )

    def run_batched(
        self,
        groups: Iterable[tuple[str, dict[str, Any], Sequence[dict[str, Any]]]],
        *,
        max_groups: int | None = None,
        gradient_sync: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
    ) -> BatchTrainingReport:
        """Use one cross-group generation batch, then update groups separately."""
        selected = []
        for group in groups:
            if max_groups is not None and len(selected) >= max_groups:
                break
            selected.append(group)
        started = time.perf_counter()
        _, stats = self.coordinator.run_groups_batched(selected, gradient_sync=gradient_sync, on_update=on_update)
        elapsed = max(time.perf_counter() - started, 1e-9)
        bridge = self.coordinator.bridge
        return BatchTrainingReport(len(selected), stats.groups, stats.rollouts, stats.updates, elapsed, stats.rollouts / elapsed, stats.updates / elapsed, stats.optimizer_steps, stats.recompute_batches, stats.recompute_requests, float(getattr(bridge, "last_tensorize_recompute_seconds", 0.0)), float(getattr(bridge, "last_subtb_update_seconds", 0.0)), stats.rollout_seconds, stats.action_generation_seconds, stats.stage2_generation_seconds, stats.action_batch_size, stats.stage2_batch_size, int(getattr(bridge, "last_excluded_rollouts", 0)), int(getattr(bridge, "last_valid_rollouts", stats.rollouts)), int(getattr(bridge, "last_unique_recompute_requests", 0)), int(getattr(bridge, "last_recompute_chunks", 0)))
