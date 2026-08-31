"""Utilities for recomputing current-policy token log probabilities."""

from __future__ import annotations

import torch


def sum_token_log_probs(token_log_probs: torch.Tensor, spans: list[tuple[int, int] | None]) -> torch.Tensor:
    """Aggregate generated token log-probs into semantic policy edges."""

    if token_log_probs.ndim != 1:
        raise ValueError("token_log_probs must be one-dimensional")
    values = []
    for span in spans:
        if span is None:
            values.append(token_log_probs.new_zeros(()))
            continue
        start, stop = span
        if not 0 <= start < stop <= token_log_probs.numel():
            raise ValueError(f"invalid token span: {span}")
        values.append(token_log_probs[start:stop].sum())
    return torch.stack(values)
