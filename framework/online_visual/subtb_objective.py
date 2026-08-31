"""Framework facade over SER's tested semantic-boundary SubTB core."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


def _load_core():
    path = Path(__file__).resolve().parents[2] / "scripts/training/online_subtb_core_v1.py"
    spec = importlib.util.spec_from_file_location("ser_online_subtb_core_v1", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load SubTB core from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_core = _load_core()
BoundaryTrajectory = _core.BoundaryTrajectory
SubTBLossOutput = _core.SubTBLossOutput
semantic_subtb_loss = _core.semantic_subtb_loss
edge_log_probabilities = _core.edge_log_probabilities
require_policy_backbone_gradients = _core.require_policy_backbone_gradients

__all__ = [
    "BoundaryTrajectory",
    "SubTBLossOutput",
    "edge_log_probabilities",
    "require_policy_backbone_gradients",
    "semantic_subtb_loss",
]
