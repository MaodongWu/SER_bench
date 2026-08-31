"""Standalone vLLM batch rollout worker facade.

The worker is deliberately backend-agnostic: the existing vLLM engine or
OpenAI-compatible backend supplies ``generate_batch`` while this layer owns
only request/group metadata and rollout dispatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..batch_rollout import BatchOnlineVisualRollout, BatchRolloutItem


@dataclass(frozen=True)
class WorkerBatch:
    group_id: str
    condition: dict[str, Any]
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class WorkerBatchResult:
    group_id: str
    condition: dict[str, Any]
    items: tuple[BatchRolloutItem, ...]


class VLLMBatchWorker:
    """Execute one explicit group through the SER batch rollout state machine."""

    def __init__(self, rollout: BatchOnlineVisualRollout):
        self.rollout = rollout

    def run(self, batch: WorkerBatch) -> WorkerBatchResult:
        if not batch.rows:
            raise ValueError("worker batch must contain at least one row")
        items = tuple(self.rollout.run_batch(batch.rows))
        if len(items) != len(batch.rows):
            raise RuntimeError("batch rollout returned an unexpected item count")
        return WorkerBatchResult(batch.group_id, dict(batch.condition), items)

    def run_many(self, batches: Sequence[WorkerBatch]) -> list[WorkerBatchResult]:
        return [self.run(batch) for batch in batches]
