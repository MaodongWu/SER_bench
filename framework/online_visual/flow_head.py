"""Train-time scalar state-flow head F_phi."""

from __future__ import annotations

import torch
from torch import nn


class StateFlowHead(nn.Module):
    """Map a semantic-state hidden representation to log F_phi(s).

    The head is used by SubTB during training. It is deliberately not exposed
    as an inference-time crop selector.
    """

    def __init__(self, hidden_size: int, bottleneck: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 1),
        )

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        if hidden_state.ndim < 2 or hidden_state.shape[-1] != self.net[1].in_features:
            raise ValueError("hidden_state must have shape [..., hidden_size]")
        return self.net(hidden_state).squeeze(-1)
