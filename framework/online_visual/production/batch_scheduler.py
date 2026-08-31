"""Active-request scheduler for batched online visual environments."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable, Sequence


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    messages: list[dict[str, Any]]
    kwargs: dict[str, Any]


class ActiveRequestScheduler:
    """Submit active trajectory turns concurrently.

    The environment/state machine stays outside this scheduler.  After a
    tool action, the caller executes the crop and enqueues the next request;
    this is the same active-request pattern used by mature agent RL systems.
    """

    def __init__(self, service: Any, max_in_flight: int = 32):
        self.service = service
        self.max_in_flight = max(1, int(max_in_flight))

    async def step(self, requests: Sequence[GenerationRequest]) -> list[Any]:
        if not requests:
            return []
        limited = list(requests[: self.max_in_flight])
        payload = [(item.request_id, item.messages, item.kwargs) for item in limited]
        return await self.service.generate_many(payload)

    async def drain(
        self,
        initial: Sequence[GenerationRequest],
        advance: Callable[[GenerationRequest, Any], Awaitable[GenerationRequest | None]],
    ) -> list[Any]:
        """Run turns until all active trajectories return ``None``."""

        active = list(initial)
        finished: list[Any] = []
        while active:
            outputs = await self.step(active)
            next_active: list[GenerationRequest] = []
            for request, output in zip(active, outputs):
                successor = await advance(request, output)
                if successor is None:
                    finished.append(output)
                else:
                    next_active.append(successor)
            active = next_active
        return finished
