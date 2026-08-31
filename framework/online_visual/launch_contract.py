"""Distributed launch and padding helpers used by the formal entry point."""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from typing import Any

import torch


class DistributedGradientReducer:
    """Explicit, backend-agnostic gradient reduction for online updates.

    Rollout workers may use raw modules (variable-length multimodal inputs do
    not fit DDP forward collectives).  This reducer is the single update
    boundary: it validates flags on every rank, materializes missing grads as
    zeros, then averages gradients before the caller performs one optimizer
    step.  With one rank it still enforces the same validity contract.
    """

    def __init__(self, parameters: list[torch.nn.Parameter], world_size: int | None = None):
        self.parameters = parameters
        self.world_size = int(world_size if world_size is not None else torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1)
        if self.world_size < 1:
            raise ValueError("world_size must be positive")

    def reduce(self, *, actor_gradients_valid: bool, flow_gradients_valid: bool) -> None:
        if self.world_size <= 1 or not torch.distributed.is_initialized():
            if not actor_gradients_valid or not flow_gradients_valid:
                raise RuntimeError(
                    f"invalid gradients before synchronization: actor_valid={actor_gradients_valid}, flow_valid={flow_gradients_valid}"
                )
            return
        device = self.parameters[0].device
        flags = torch.tensor([int(actor_gradients_valid), int(flow_gradients_valid)], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MIN)
        if not bool(flags.all()):
            raise RuntimeError("at least one rank produced invalid gradients")
        for parameter in self.parameters:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
            parameter.grad.div_(self.world_size)


@contextmanager
def distributed_context(backend: str = "nccl"):
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    if world_size <= 1:
        with nullcontext():
            yield
        return
    initialized_here = False
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend=backend)
        initialized_here = True
    try:
        yield
    finally:
        if initialized_here and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def wrap_module(module: torch.nn.Module, mode: str = "none", device_id: int | None = None) -> torch.nn.Module:
    if mode == "none" or not torch.distributed.is_initialized():
        return module
    if mode == "ddp":
        return torch.nn.parallel.DistributedDataParallel(module, device_ids=[device_id] if device_id is not None else None)
    if mode == "fsdp":
        from torch.distributed.fsdp import FullyShardedDataParallel

        return FullyShardedDataParallel(module)
    raise ValueError(f"unknown distributed mode: {mode}")
