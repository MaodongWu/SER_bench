"""Recompute actor probabilities and state representations after rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from .backends import GenerationBackend
from .online_rollout import RolloutResult


@dataclass
class TensorizedRollout:
    edge_log_probs: torch.Tensor
    edge_token_lengths: torch.Tensor
    edge_policy_mask: torch.Tensor
    state_representations: torch.Tensor
    reward: float
    # For K rollouts of one condition, each path receives 1/K so the
    # condition contributes one unit of SubTB mass instead of K units.
    trajectory_weight: float = 1.0
    group_id: str | None = None


def tensorize_rollout(result: RolloutResult, actor_backend: Any) -> TensorizedRollout:
    """Use the current actor, rather than rollout cache, for SubTB inputs."""

    # Align by the trajectory's policy-edge token spans.  A model may produce
    # an untagged direct answer, which is still a valid policy edge even when
    # the semantic parser cannot find <answer>...</answer>.
    policy_spans = {
        tuple(edge.token_span)
        for edge in result.trajectory.edges
        if edge.kind == "policy" and edge.token_span is not None
    }
    policy_records = [
        record for record in result.segments
        if tuple(record["token_span"]) in policy_spans
    ]
    if len(policy_records) != len(policy_spans):
        raise RuntimeError(
            "rollout segments do not provide exactly one record per policy edge: "
            f"edges={len(policy_spans)}, records={len(policy_records)}"
        )
    recompute_cache: dict[str, dict[str, Any]] = {}
    recomputed: list[dict[str, Any]] = []
    for record in policy_records:
        output = record["output"]
        if not hasattr(actor_backend, "recompute"):
            raise TypeError("actor_backend must expose recompute(messages, token_ids)")
        recompute_id = record.get("recompute_id")
        if recompute_id is None:
            current = actor_backend.recompute(record["messages"], output.token_ids)
            token_slice = (0, len(output.token_ids))
        else:
            key = str(recompute_id)
            if key not in recompute_cache:
                recompute_cache[key] = actor_backend.recompute(
                    record["messages"], record["recompute_token_ids"]
                )
            full = recompute_cache[key]
            token_slice = tuple(record["recompute_slice"])
            start, stop = token_slice
            full_log_probs = full["token_log_probs"]
            if not 0 <= start < stop <= int(full_log_probs.numel()):
                raise ValueError(f"invalid recompute token slice: {token_slice}")
            response_hidden = full.get("response_hidden_states")
            if response_hidden is None:
                raise RuntimeError(
                    "split semantic edges require response_hidden_states from "
                    "one exact-context actor recomputation"
                )
            if int(response_hidden.shape[0]) != int(full_log_probs.numel()):
                raise RuntimeError("response hidden states and token log-probs are misaligned")
            current = {
                **full,
                "token_log_probs": full_log_probs[start:stop],
                "boundary_hidden": (
                    full["boundary_hidden"] if start == 0 else response_hidden[start - 1]
                ),
                "end_hidden": response_hidden[stop - 1],
            }
        recomputed.append(current)

    policy_index = 0
    edge_values: list[torch.Tensor] = []
    edge_lengths: list[int] = []
    edge_policy_mask: list[bool] = []
    state_values: dict[int, torch.Tensor] = {}
    last_end_hidden: torch.Tensor | None = None
    for edge in result.trajectory.edges:
        if edge.kind == "environment":
            edge_values.append(torch.zeros((), device=recomputed[0]["boundary_hidden"].device if recomputed else "cpu"))
            edge_lengths.append(0)
            edge_policy_mask.append(False)
            if last_end_hidden is not None:
                state_values[edge.target_index] = last_end_hidden
            continue
        current = recomputed[policy_index]
        policy_index += 1
        edge_values.append(current["token_log_probs"].float().sum())
        edge_lengths.append(int(current["token_log_probs"].numel()))
        edge_policy_mask.append(True)
        state_values[edge.source_index] = current["boundary_hidden"]
        last_end_hidden = current["end_hidden"]
        if edge.target_index < len(result.trajectory.states) and result.trajectory.states[edge.target_index].kind in {"action_committed", "evidence_written"}:
            state_values[edge.target_index] = current["end_hidden"]

    expected_states = result.trajectory.states[:-1]
    if policy_index != len(recomputed):
        raise RuntimeError(
            f"unused policy recomputations: consumed={policy_index}, available={len(recomputed)}"
        )
    missing = [state.index for state in expected_states if state.index not in state_values]
    if missing:
        raise RuntimeError(f"missing state representations for semantic states: {missing}")
    # Keep F_phi in stable fp32 even though Qwen's hidden states are bf16.
    state_tensor = torch.stack([state_values[state.index].float() for state in expected_states])
    edge_tensor = torch.stack(edge_values)
    reward = float(result.trajectory.terminal_reward if result.trajectory.terminal_reward is not None else 0.0)
    return TensorizedRollout(
        edge_log_probs=edge_tensor,
        edge_token_lengths=torch.tensor(edge_lengths, dtype=torch.long, device=edge_tensor.device),
        edge_policy_mask=torch.tensor(edge_policy_mask, dtype=torch.bool, device=edge_tensor.device),
        state_representations=state_tensor,
        reward=reward,
    )


def tensorize_rollouts_batch(results: Sequence[RolloutResult], actor_backend: Any) -> list[TensorizedRollout]:
    """Tensorize several rollouts, using optional backend batch recomputation.

    Backends can provide ``recompute_batch`` as an optimization. Without it,
    this falls back to the established, correctness-tested single path.
    """
    if not results:
        return []
    if not hasattr(actor_backend, "recompute_batch"):
        return [tensorize_rollout(result, actor_backend) for result in results]
    requests: list[tuple[list[dict[str, Any]], list[int]]] = []
    request_keys: set[tuple[Any, str]] = set()
    for result in results:
        for record in result.segments:
            if any(edge.kind == "policy" and tuple(edge.token_span or ()) == tuple(record["token_span"]) for edge in result.trajectory.edges):
                token_ids = list(record.get("recompute_token_ids", record["output"].token_ids))
                # Split semantic edges (evidence/answer) share one exact
                # stage-2 context. Recompute that context once; tensorization
                # slices the cached result for each edge later.
                recompute_id = record.get("recompute_id")
                # A missing recompute_id means an independent exact context.
                # Do not collapse unrelated action requests merely because
                # their sampled token ids happen to match.
                context_key = recompute_id if recompute_id is not None else id(record["messages"])
                key = (context_key, repr(token_ids))
                if key in request_keys:
                    continue
                request_keys.add(key)
                requests.append((record["messages"], token_ids))
    values = actor_backend.recompute_batch(requests)
    # Expose the actual deduplicated request count for production telemetry.
    # This is distinct from the number of rollout results.
    try:
        actor_backend.last_recompute_request_count = len(requests)
    except Exception:
        pass
    if len(values) != len(requests):
        raise RuntimeError(f"recompute_batch returned {len(values)} results for {len(requests)} requests")

    class _Cached:
        def __init__(self, backend: Any, reqs: list[tuple[list[dict[str, Any]], list[int]]], vals: list[dict[str, Any]]):
            self.backend = backend
            self.values = {(id(m), repr(ids)): value for (m, ids), value in zip(reqs, vals)}
        def recompute(self, messages: list[dict[str, Any]], token_ids: list[int]) -> dict[str, Any]:
            key = (id(messages), repr(list(token_ids)))
            if key in self.values:
                return self.values[key]
            return self.backend.recompute(messages, token_ids)
        def split_response_at(self, token_ids: list[int], marker: str) -> int | None:
            return self.backend.split_response_at(token_ids, marker)

    cached = _Cached(actor_backend, requests, values)
    return [tensorize_rollout(result, cached) for result in results]
