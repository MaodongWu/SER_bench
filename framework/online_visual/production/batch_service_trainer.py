"""End-to-end standalone service-side batch training orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .batch_trainer_runner import BatchTrainerRunner, BatchTrainingReport
from .group_assembler import GroupAssembler
from .vllm_batch_worker import VLLMBatchWorker, WorkerBatch


@dataclass(frozen=True)
class ServiceTrainerConfig:
    rollouts_per_group: int
    group_key: str = "group_id"
    condition_keys: tuple[str, ...] = ("question", "reference")
    allow_incomplete: bool = False


class BatchServiceTrainer:
    """Build worker batches from rows and feed them to the new runner."""

    def __init__(self, worker: VLLMBatchWorker, runner: BatchTrainerRunner, config: ServiceTrainerConfig):
        self.worker = worker
        self.runner = runner
        self.config = config

    def train_rows(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        max_groups: int | None = None,
        gradient_sync: Any | None = None,
        on_update: Any | None = None,
    ) -> BatchTrainingReport:
        assembler = GroupAssembler(self.config.rollouts_per_group)
        assembled = assembler.assemble(
            rows,
            group_key=self.config.group_key,
            condition_keys=self.config.condition_keys,
            allow_incomplete=self.config.allow_incomplete,
        )
        batches = (WorkerBatch(group.group_id, group.condition, group.rows) for group in assembled)
        return self.train_worker_batches(
            batches, max_groups=max_groups, gradient_sync=gradient_sync, on_update=on_update
        )

    def train_worker_batches(
        self,
        batches: Iterable[WorkerBatch],
        *,
        max_groups: int | None = None,
        gradient_sync: Any | None = None,
        on_update: Any | None = None,
    ) -> BatchTrainingReport:
        """Train pre-generated worker batches without regenerating requests."""
        seen = updated = rollouts = updates = 0
        for batch in batches:
            if max_groups is not None and seen >= max_groups:
                break
            seen += 1
            result = self.worker.run(batch)
            update = self.runner.coordinator.bridge.update_group(
                result.group_id,
                result.condition,
                result.items,
                gradient_sync=gradient_sync,
            )
            updated += 1
            rollouts += len(result.items)
            updates += 1
            if on_update is not None:
                on_update(update)
        return BatchTrainingReport(seen, updated, rollouts, updates)
