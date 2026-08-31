"""Deterministic sharding primitives for distributed HF recomputation.

The production runner can use these helpers to assign trajectory chunks to
GPU workers without changing ordering or group ownership.  They are kept
framework-only and CPU-testable; worker processes remain responsible for
their own model/device lifetime.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RecomputeShard:
    worker_id: int
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


def plan_recompute_shards(total: int, workers: int, chunk_size: int) -> list[RecomputeShard]:
    """Plan contiguous chunks round-robin across workers.

    Contiguous chunks preserve the input order within each worker, while the
    returned plan makes the global merge order explicit. Empty workers are not
    emitted, which keeps collective scheduling deterministic for small smoke
    batches.
    """
    if total < 0 or workers < 1 or chunk_size < 1:
        raise ValueError("total >= 0, workers >= 1 and chunk_size >= 1 required")
    shards: list[RecomputeShard] = []
    for start in range(0, total, chunk_size):
        index = len(shards)
        shards.append(RecomputeShard(index % workers, start, min(total, start + chunk_size)))
    return shards


def merge_sharded_results(total: int, shards: Sequence[RecomputeShard], results: Sequence[Sequence[T]]) -> list[T]:
    """Merge worker outputs into original trajectory order with validation."""
    if len(shards) != len(results):
        raise ValueError("one result sequence is required per shard")
    merged: list[T | None] = [None] * total
    for shard, values in zip(shards, results):
        if len(values) != shard.size:
            raise ValueError(f"worker {shard.worker_id} returned {len(values)} values for {shard.size} rows")
        for offset, value in enumerate(values):
            position = shard.start + offset
            if position >= total or merged[position] is not None:
                raise ValueError("overlapping or out-of-range recompute shard")
            merged[position] = value
    if any(value is None for value in merged):
        raise ValueError("recompute shards do not cover the full batch")
    return [value for value in merged if value is not None]
