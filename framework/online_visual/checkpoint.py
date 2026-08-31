"""Atomic checkpoints for actor, flow head and optimizer state."""

from __future__ import annotations

from pathlib import Path
import os
import tempfile
from typing import Any

import torch


def _unwrap(module: Any) -> Any:
    """Remove DDP/FSDP-style wrappers before inspecting or saving a module."""

    while hasattr(module, "module"):
        module = module.module
    return module


def _actor_state(actor: Any) -> tuple[str, dict[str, Any]]:
    """Return a compact actor state for LoRA and a full state otherwise."""

    actor = _unwrap(actor)
    if hasattr(actor, "peft_config"):
        # PeftModel.state_dict() may include the frozen base model.  Saving
        # only trainable tensors keeps online smoke/checkpoint I/O bounded.
        state = {
            name: parameter.detach().cpu()
            for name, parameter in actor.named_parameters()
            if parameter.requires_grad
        }
        return "trainable_parameters", state
    return "full_state_dict", actor.state_dict()


def save_checkpoint(path: str | Path, *, actor: Any, flow_head: Any, optimizer: Any, step: int, metadata: dict[str, Any] | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    actor_state_kind, actor_state = _actor_state(actor)
    actor = _unwrap(actor)
    flow_head = _unwrap(flow_head)
    payload = {
        "schema": "ser_online_visual_subtb_checkpoint_v1",
        "step": int(step),
        "actor_state_kind": actor_state_kind,
        "actor": actor_state,
        "flow_head": flow_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "metadata": metadata or {},
    }
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_checkpoint(path: str | Path, *, actor: Any, flow_head: Any, optimizer: Any | None = None, map_location: str = "cpu") -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("schema") != "ser_online_visual_subtb_checkpoint_v1":
        raise ValueError(f"unsupported checkpoint schema: {payload.get('schema')}")
    if payload.get("actor_state_kind") == "trainable_parameters":
        current = actor.state_dict()
        current.update(payload["actor"])
        actor.load_state_dict(current)
    else:
        actor.load_state_dict(payload["actor"])
    flow_head.load_state_dict(payload["flow_head"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
