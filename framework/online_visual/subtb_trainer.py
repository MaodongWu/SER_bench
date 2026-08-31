"""DDP/FSDP-friendly online semantic-boundary SubTB trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable
from itertools import chain

import torch

from .checkpoint import save_checkpoint
from .flow_head import StateFlowHead
from .rollout_tensorizer import TensorizedRollout
from . import subtb_objective as core
from .production.group_subtb import assign_group_weights, validate_group_rewards


@dataclass
class TrainerMetrics:
    loss: float
    residual_rms: float
    reward_mean: float
    step: int
    actor_grad_norm: float
    flow_grad_norm: float
    actor_nonzero_grad_parameter_count: int
    flow_nonzero_grad_parameter_count: int
    actor_grad_present: bool
    flow_grad_present: bool
    actor_finite_grad: bool
    flow_finite_grad: bool


class OnlineSubTBTrainer:
    """Train Qwen policy parameters and F_phi together.

    Actor forward/recompute is intentionally supplied by the caller. This
    keeps the code compatible with HuggingFace, FSDP and an upstream verl
    actor worker without introducing a second policy model. The trainer is
    on-policy by contract: one update is made for each freshly rolled-out
    batch, and the same tensorized batch must not be reused after the update.
    """

    def __init__(self, actor: torch.nn.Module, flow_head: StateFlowHead, optimizer: torch.optim.Optimizer, subtb_lambda: float = 0.9, reward_floor: float = 1e-4, grad_clip: float = 1.0, policy_logprob_reduction: str = "sum", subtb_weighting: str = "trajectory", trajectory_weighting: str = "group_mean"):
        self.actor = actor
        self.flow_head = flow_head
        self.optimizer = optimizer
        self.subtb_lambda = subtb_lambda
        self.reward_floor = reward_floor
        self.grad_clip = grad_clip
        if policy_logprob_reduction not in {"sum", "mean"}:
            raise ValueError("policy_logprob_reduction must be 'sum' or 'mean'")
        self.policy_logprob_reduction = policy_logprob_reduction
        if subtb_weighting not in {"trajectory", "subtrajectory"}:
            raise ValueError("subtb_weighting must be 'trajectory' or 'subtrajectory'")
        self.subtb_weighting = subtb_weighting
        self.trajectory_weighting = trajectory_weighting
        self.step = 0

    @staticmethod
    def _gradient_metrics(parameters: list[torch.nn.Parameter]) -> tuple[float, int, bool, bool]:
        gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
        if not gradients:
            return 0.0, 0, False, False
        finite = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        nonzero = sum(int(bool(torch.count_nonzero(gradient))) for gradient in gradients)
        norm_squared = sum(
            float(gradient.detach().float().pow(2).sum().cpu())
            for gradient in gradients
        )
        return norm_squared ** 0.5, nonzero, finite, True

    @staticmethod
    def _pad(values: list[torch.Tensor], fill: float = 0.0) -> torch.Tensor:
        maximum = max(int(value.shape[0]) for value in values)
        output = values[0].new_full((len(values), maximum), fill)
        for index, value in enumerate(values):
            output[index, : value.shape[0]] = value
        return output

    def train_batch(self, rollouts: Iterable[TensorizedRollout], gradient_sync: Any | None = None) -> TrainerMetrics:
        rows = list(rollouts)
        if not rows:
            raise ValueError("train_batch requires at least one rollout")
        self.optimizer.zero_grad(set_to_none=True)
        for row in rows:
            environment_values = row.edge_log_probs[~row.edge_policy_mask]
            if environment_values.numel() and not torch.allclose(environment_values, torch.zeros_like(environment_values)):
                raise ValueError("environment transitions must have zero policy log-probability")
        log_flows = [self.flow_head(row.state_representations) for row in rows]
        edge_rows = []
        for row in rows:
            values = row.edge_log_probs
            if self.policy_logprob_reduction == "mean":
                values = values / row.edge_token_lengths.to(values.dtype).clamp_min(1)
            edge_rows.append(values)
        edge_log_probs = self._pad(edge_rows)
        flow_tensor = self._pad(log_flows)
        lengths = torch.tensor([row.edge_log_probs.numel() for row in rows], dtype=torch.long, device=edge_log_probs.device)
        rewards = torch.tensor([max(self.reward_floor, row.reward) for row in rows], dtype=edge_log_probs.dtype, device=edge_log_probs.device).log()
        trajectory_weights = torch.tensor(
            [float(row.trajectory_weight) for row in rows],
            dtype=edge_log_probs.dtype,
            device=edge_log_probs.device,
        )
        output = core.semantic_subtb_loss(
            flow_tensor,
            edge_log_probs,
            rewards,
            lengths,
            subtb_lambda=self.subtb_lambda,
            trajectory_weights=trajectory_weights,
            normalize_by_trajectory=self.subtb_weighting == "trajectory",
        )
        output.loss.backward()
        actor_parameters = [parameter for parameter in self.actor.parameters() if parameter.requires_grad]
        flow_parameters = [parameter for parameter in self.flow_head.parameters() if parameter.requires_grad]
        actor_grad_norm, actor_nonzero, actor_finite, actor_present = self._gradient_metrics(actor_parameters)
        flow_grad_norm, flow_nonzero, flow_finite, flow_present = self._gradient_metrics(flow_parameters)
        actor_valid = actor_present and actor_finite and actor_nonzero > 0
        flow_valid = flow_present and flow_finite
        if gradient_sync is not None:
            # The distributed callback first reduces these validity flags so
            # every rank either enters the parameter collectives or aborts
            # together. A rank-local pre-collective exception could otherwise
            # strand its peers inside all_reduce.
            gradient_sync(actor_gradients_valid=actor_valid, flow_gradients_valid=flow_valid)
        elif not actor_valid or not flow_valid:
            raise RuntimeError(
                "invalid gradients before update: "
                f"actor_valid={actor_valid}, flow_valid={flow_valid}"
            )
        # Validate the synchronized gradients as well. This catches a
        # collective overflow and makes the formal actor-gradient invariant a
        # runtime contract rather than a dormant helper.
        core.require_policy_backbone_gradients(list(self.actor.named_parameters()))
        actor_grad_norm, actor_nonzero, actor_finite, actor_present = self._gradient_metrics(actor_parameters)
        flow_grad_norm, flow_nonzero, flow_finite, flow_present = self._gradient_metrics(flow_parameters)
        if not actor_present or not actor_finite or actor_nonzero == 0:
            raise RuntimeError("invalid VLM actor gradients after synchronization")
        if not flow_present or not flow_finite:
            raise RuntimeError("missing or non-finite StateFlow gradients after synchronization")
        torch.nn.utils.clip_grad_norm_([*actor_parameters, *flow_parameters], self.grad_clip)
        self.optimizer.step()
        self.step += 1
        return TrainerMetrics(
            loss=float(output.loss.detach()),
            residual_rms=float(output.residual_rms.detach()),
            reward_mean=sum(row.reward for row in rows) / len(rows),
            step=self.step,
            actor_grad_norm=actor_grad_norm,
            flow_grad_norm=flow_grad_norm,
            actor_nonzero_grad_parameter_count=actor_nonzero,
            flow_nonzero_grad_parameter_count=flow_nonzero,
            actor_grad_present=actor_present,
            flow_grad_present=flow_present,
            actor_finite_grad=actor_finite,
            flow_finite_grad=flow_finite,
        )

    def train_group_batch_chunked(
        self,
        chunks: Iterable[Iterable[TensorizedRollout]],
        gradient_sync: Any | None = None,
        total_rows: int | None = None,
    ) -> TrainerMetrics:
        """Accumulate SubTB gradients over tensorized chunks and step once.

        Each chunk owns and releases its forward graph after ``backward``;
        this is the memory-safe path for large cross-group updates.  The
        caller must apply group weights before passing chunks and normalize
        each chunk by the same total trajectory count.
        """
        chunk_iter = iter(chunks)
        first = list(next(chunk_iter, []))
        if not first:
            raise ValueError("train_group_batch_chunked requires at least one chunk")
        chunk_iter = chain((first,), chunk_iter)
        if total_rows is None:
            raise ValueError("total_rows is required for chunked training")
        self.optimizer.zero_grad(set_to_none=True)
        total = int(total_rows)
        loss_sum = 0.0
        residual_sum = 0.0
        reward_sum = 0.0
        for chunk in chunk_iter:
            reward_sum += sum(float(row.reward) for row in chunk)
            for row in chunk:
                environment_values = row.edge_log_probs[~row.edge_policy_mask]
                if environment_values.numel() and not torch.allclose(environment_values, torch.zeros_like(environment_values)):
                    raise ValueError("environment transitions must have zero policy log-probability")
            log_flows = [self.flow_head(row.state_representations) for row in chunk]
            edge_rows = []
            for row in chunk:
                values = row.edge_log_probs
                if self.policy_logprob_reduction == "mean":
                    values = values / row.edge_token_lengths.to(values.dtype).clamp_min(1)
                edge_rows.append(values)
            edge_log_probs = self._pad(edge_rows)
            flow_tensor = self._pad(log_flows)
            lengths = torch.tensor([row.edge_log_probs.numel() for row in chunk], dtype=torch.long, device=edge_log_probs.device)
            rewards = torch.tensor([max(self.reward_floor, row.reward) for row in chunk], dtype=edge_log_probs.dtype, device=edge_log_probs.device).log()
            weights = torch.tensor([float(row.trajectory_weight) for row in chunk], dtype=edge_log_probs.dtype, device=edge_log_probs.device)
            output = core.semantic_subtb_loss(
                flow_tensor, edge_log_probs, rewards, lengths,
                subtb_lambda=self.subtb_lambda, trajectory_weights=weights,
                normalize_by_trajectory=self.subtb_weighting == "trajectory",
            )
            # Scale each chunk so the accumulated gradient equals one full
            # batch loss, rather than giving larger chunks more influence.
            scale = len(chunk) / total
            (output.loss * scale).backward()
            loss_sum += float(output.loss.detach()) * scale
            residual_sum += float(output.residual_rms.detach()) * scale
            del output, flow_tensor, edge_log_probs, log_flows
        actor_parameters = [p for p in self.actor.parameters() if p.requires_grad]
        flow_parameters = [p for p in self.flow_head.parameters() if p.requires_grad]
        actor_valid = bool(self._gradient_metrics(actor_parameters)[2] and self._gradient_metrics(actor_parameters)[1] > 0)
        flow_valid = bool(self._gradient_metrics(flow_parameters)[2] and self._gradient_metrics(flow_parameters)[3])
        if gradient_sync is not None:
            gradient_sync(actor_gradients_valid=actor_valid, flow_gradients_valid=flow_valid)
        elif not actor_valid or not flow_valid:
            raise RuntimeError(f"invalid gradients before update: actor_valid={actor_valid}, flow_valid={flow_valid}")
        core.require_policy_backbone_gradients(list(self.actor.named_parameters()))
        actor_grad_norm, actor_nonzero, actor_finite, actor_present = self._gradient_metrics(actor_parameters)
        flow_grad_norm, flow_nonzero, flow_finite, flow_present = self._gradient_metrics(flow_parameters)
        if not actor_present or not actor_finite or actor_nonzero == 0:
            raise RuntimeError("invalid VLM actor gradients after synchronization")
        if not flow_present or not flow_finite:
            raise RuntimeError("missing or non-finite StateFlow gradients after synchronization")
        torch.nn.utils.clip_grad_norm_([*actor_parameters, *flow_parameters], self.grad_clip)
        self.optimizer.step(); self.step += 1
        return TrainerMetrics(loss_sum, residual_sum, reward_sum / total, self.step,
            actor_grad_norm, flow_grad_norm, actor_nonzero, flow_nonzero,
            actor_present, flow_present, actor_finite, flow_finite)

    def train_group_batch(self, groups: Iterable[tuple[str, Iterable[TensorizedRollout]]], gradient_sync: Any | None = None) -> TrainerMetrics:
        """Train once on K-path groups without turning them into a ranking loss.

        Every group is one conditioning question.  Its K paths keep their
        absolute rewards and semantic SubTB residuals; ``1/K`` weighting only
        prevents repeated sampling of one question from changing its batch
        mass.  The shared actor and flow head are where the paths cooperate.
        """

        rows: list[TensorizedRollout] = []
        for group_id, group_rows in groups:
            group_rows = list(group_rows)
            if not group_rows:
                continue
            for row in group_rows:
                row.group_id = str(group_id)
            rows.extend(assign_group_weights(group_rows, mode=self.trajectory_weighting))
        if not rows:
            raise ValueError("train_group_batch requires at least one trajectory group")
        validate_group_rewards(rows)
        return self.train_batch(rows, gradient_sync=gradient_sync)

    def save(self, path: str, metadata: dict[str, Any] | None = None) -> None:
        save_checkpoint(path, actor=self.actor, flow_head=self.flow_head, optimizer=self.optimizer, step=self.step, metadata=metadata)
