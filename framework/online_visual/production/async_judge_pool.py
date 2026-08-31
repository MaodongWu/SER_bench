"""Bounded asynchronous execution for the existing synchronous judge API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence


@dataclass(frozen=True)
class JudgeTask:
    index: int
    question: str
    reference: str
    answer: str
    evidence: str
    images: list[Any]


class AsyncJudgePool:
    """Run terminal judge calls concurrently without changing reward semantics.

    The current ``ExternalVisionRewardJudge`` is synchronous.  Running it in
    bounded worker threads removes the per-trajectory blocking wait while
    retaining its parsing, retry, and authentication behavior.
    """

    def __init__(self, judge: Any, concurrency: int = 8):
        if concurrency < 1:
            raise ValueError("judge concurrency must be positive")
        self.judge = judge
        self.semaphore = asyncio.Semaphore(concurrency)

    async def _one(self, task: JudgeTask) -> tuple[int, Any]:
        async with self.semaphore:
            value = await asyncio.to_thread(
                self.judge.score,
                task.question,
                task.reference,
                task.answer,
                task.evidence,
                task.images,
            )
            return task.index, value

    async def score(self, tasks: Sequence[JudgeTask]) -> list[Any]:
        results = await asyncio.gather(*(self._one(task) for task in tasks))
        ordered = [None] * len(tasks)
        for index, value in results:
            ordered[index] = value
        return ordered
