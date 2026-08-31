"""Independent batch-rollout to SubTB training bridge.

This module intentionally does not modify SER's legacy trainer.  It provides
the seam for a future vLLM rollout worker: generated batch items are converted
to canonical trajectories, tensorized under the current actor, weighted by
question group, and handed to the existing SubTB trainer.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Sequence

from ..batch_rollout import BatchRolloutItem
from ..rollout_tensorizer import tensorize_rollouts_batch
from ..reward_adapter import RewardComponents, compose_terminal_reward
from .group_subtb import assign_group_weights
from .trajectory_buffer import TrajectoryBuffer


@dataclass(frozen=True)
class BatchSubTBUpdate:
    """Result of one question-group update window."""

    group_id: str
    rollout_count: int
    metric: Any
    optimizer_steps: int = 1
    tensorize_recompute_seconds: float = 0.0
    subtb_update_seconds: float = 0.0


class BatchSubTBBridge:
    """Adapt vLLM batch outputs to ``OnlineSubTBTrainer`` without legacy edits."""

    def __init__(self, trainer: Any, actor_backend: Any, buffer: TrajectoryBuffer | None = None, audit_output: str | None = None, reward_fn: Any | None = None, reward_manager: Any | None = None, judge_concurrency: int = 1, recompute_chunk_size: int = 0, recompute_dispatch: Callable[[Sequence[Any], int], Sequence[Any]] | None = None):
        self.trainer = trainer
        self.actor_backend = actor_backend
        self.buffer = buffer or TrajectoryBuffer()
        self.recompute_batches = 0
        self.recompute_requests = 0
        self.last_excluded_rollouts = 0
        self.last_valid_rollouts = 0
        self.last_unique_recompute_requests = 0
        self.last_recompute_chunks = 0
        self.last_tensorize_recompute_seconds = 0.0
        self.last_subtb_update_seconds = 0.0
        self.audit_output = Path(audit_output) if audit_output else None
        self.reward_fn = reward_fn
        # ``reward_manager`` is the FlowRL extension seam.  Keep reward_fn as
        # a backwards-compatible single-provider path, but never allow both
        # to be active because that would score a rollout twice.
        if reward_fn is not None and reward_manager is not None:
            raise ValueError("pass reward_manager or reward_fn, not both")
        self.reward_manager = reward_manager
        self.judge_concurrency = max(1, int(judge_concurrency))
        self.recompute_chunk_size = max(0, int(recompute_chunk_size))
        # Optional multi-worker hook. It receives valid RolloutResults and a
        # chunk size, and must return TensorizedRollout objects in identical
        # input order. The local tensorizer remains the safe default.
        self.recompute_dispatch = recompute_dispatch
        if self.audit_output:
            self.audit_output.parent.mkdir(parents=True, exist_ok=True)

    def _write_audit(self, group_id: str, result: Any, item: BatchRolloutItem | None = None) -> None:
        if self.audit_output is None:
            return
        trajectory = result.trajectory
        edges = trajectory.edges
        action_types = [str(edge.action_type) for edge in edges]
        metadata = trajectory.metadata or {}
        record = {
            "sample_id": trajectory.sample_id,
            "group_id": str(group_id),
            "policy_edges": sum(edge.kind == "policy" for edge in edges),
            "environment_edges": sum(edge.kind == "environment" for edge in edges),
            "action_types": action_types,
            "has_crop_edge": "crop_batch" in action_types,
            "has_evidence_edge": "evidence" in action_types,
            "has_answer_edge": "answer" in action_types,
            "failure_reason": metadata.get("failure_reason"),
            "terminal_reward": trajectory.terminal_reward,
            "reward_components": getattr(result.reward_components, "__dict__", None),
            "answer": result.answer,
            "evidence": result.evidence,
            "question": item.question if item is not None else None,
            "reference": item.reference if item is not None else None,
            "choices": item.choices if item is not None else [],
            "answer_type": item.answer_type if item is not None else None,
            "choices_source": item.choices_source if item is not None else None,
            "excluded_from_update": bool(getattr(item, "excluded_from_update", False)) if item is not None else False,
            "stage2_retry_attempted": bool(getattr(item, "stage2_retry_attempted", False)) if item is not None else False,
            "stage2_raw_output": getattr(item, "stage2_raw_output", "") if item is not None else "",
        }
        if result.reward_components is not None:
            components = result.reward_components
            record.update({
                "judge_answer_score": float(getattr(components, "answer", 0.0)),
                "judge_evidence_score": float(getattr(components, "evidence", 0.0)),
                "judge_format_score": float(getattr(components, "format", 0.0)),
            })
        with self.audit_output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _score_items(self, items: Sequence[BatchRolloutItem]) -> None:
        if self.reward_fn is None and self.reward_manager is None:
            return
        def score(item: BatchRolloutItem):
            try:
                kwargs = dict(
                    question=item.question, reference=item.reference,
                    answer=item.answer, evidence=item.evidence,
                    choices=item.choices,
                    images=[item.image, *[ob.crop for ob in item.observations]],
                )
                if self.reward_manager is not None:
                    components, scalar = self.reward_manager.score(**kwargs)
                else:
                    components = self.reward_fn(**kwargs)
                    scalar = compose_terminal_reward(components)
                return components, scalar, None
            except Exception as exc:
                # A transient judge/API failure is a hard-floor on-policy
                # outcome, not a process-fatal error. This mirrors the
                # single-rollout path and keeps every rank's update schedule
                # aligned in distributed training.
                return RewardComponents(0.0, 0.0, 0.0), 1e-4, exc
        scoreable = [item for item in items if not getattr(item, "excluded_from_update", False)]
        if scoreable:
            with ThreadPoolExecutor(max_workers=min(self.judge_concurrency, len(scoreable))) as pool:
                scored = list(pool.map(score, scoreable))
        else:
            scored = []
        scored_by_id = {id(item): components for item, (components, _, _) in zip(scoreable, scored)}
        errors_by_id = {id(item): error for item, (_, _, error) in zip(scoreable, scored) if error is not None}
        for item in items:
            components = scored_by_id.get(id(item), RewardComponents(0.0, 0.0, 0.0))
            error = errors_by_id.get(id(item))
            if error is not None:
                item.failure_reason = "external_judge_error"
                item.stage2_raw_output = getattr(item, "stage2_raw_output", "")
            if item.failure_reason == "missing_evidence":
                # Preserve semantic answer credit, but never let an external
                # judge award evidence/protocol credit to a response that
                # omitted the required evidence block.
                components = RewardComponents(**{
                    **components.__dict__, "evidence": 0.0, "format": 0.0,
                })
            if item.failure_reason == "invalid_bbox":
                components = RewardComponents(**{**components.__dict__, "invalid_bbox": -0.5})
            # Re-compose after protocol adjustments.  The manager path is
            # what makes configured grounding/crop-utility weights effective;
            # legacy reward_fn keeps the historical composition unchanged.
            if error is not None:
                result_reward = 1e-4
            elif self.reward_manager is not None:
                result_reward = self.reward_manager.compose(components)
            else:
                result_reward = compose_terminal_reward(components)
            item._reward_components = components
            item._terminal_reward = result_reward


    def update_group(
        self,
        group_id: str,
        condition: dict[str, Any],
        items: Sequence[BatchRolloutItem],
        *,
        gradient_sync: Any | None = None,
    ) -> BatchSubTBUpdate:
        """Convert one complete K-rollout group and perform one SubTB update."""
        if not items:
            raise ValueError("items must contain at least one rollout")
        self._score_items(items)
        # Materialize/audit every rollout, but keep malformed answer-stage
        # trajectories out of the policy update. They remain visible in the
        # audit so retry/exclusion rates are measurable.
        results = [item.to_rollout_result(self.actor_backend) for item in items]
        for item, result in zip(items, results):
            if hasattr(item, "_reward_components"):
                result.reward_components = item._reward_components
                result.trajectory.terminal_reward = item._terminal_reward
        for item, result in zip(items, results):
            self.buffer.append_result(group_id, condition, result)
            self._write_audit(group_id, result, item)
        valid_pairs = [(item, result) for item, result in zip(items, results) if not getattr(item, "excluded_from_update", False)]
        self.last_excluded_rollouts = len(items) - len(valid_pairs)
        self.last_valid_rollouts = len(valid_pairs)
        if not valid_pairs:
            self.buffer.retire([group_id])
            return BatchSubTBUpdate(group_id, 0, None, 0, 0.0, 0.0)
        results = [result for _, result in valid_pairs]
        self.recompute_batches += 1
        self.recompute_requests += len(results)
        started = time.perf_counter()
        self.last_tensorize_recompute_seconds = 0.0
        self.last_unique_recompute_requests = 0
        self.last_recompute_chunks = 0
        rows = (list(self.recompute_dispatch(results, len(results)))
                if self.recompute_dispatch is not None
                else tensorize_rollouts_batch(results, self.actor_backend))
        self.last_unique_recompute_requests = int(getattr(self.actor_backend, "last_recompute_request_count", len(results)))
        self.last_recompute_chunks = 1
        self.last_tensorize_recompute_seconds = time.perf_counter() - started
        for row in rows:
            row.group_id = group_id
        # ``OnlineSubTBTrainer.train_group_batch`` owns group weighting and
        # expects an iterable of ``(group_id, rows)`` pairs.  Do not pass the
        # flattened row list, which would make the trainer unpack a
        # TensorizedRollout as a tuple.
        before = int(getattr(self.trainer, "step", 0))
        started = time.perf_counter()
        metric = self.trainer.train_group_batch([(group_id, rows)], gradient_sync=gradient_sync)
        self.last_subtb_update_seconds = time.perf_counter() - started
        self.buffer.retire([group_id])
        return BatchSubTBUpdate(group_id, len(items), metric, int(getattr(self.trainer, "step", before)) - before, self.last_tensorize_recompute_seconds, self.last_subtb_update_seconds)

    def update_groups_batched(
        self,
        groups: Sequence[tuple[str, dict[str, Any], Sequence[BatchRolloutItem]]],
        *,
        gradient_sync: Any | None = None,
    ) -> list[BatchSubTBUpdate]:
        """Tensorize all groups once and perform one merged SubTB update.

        Group IDs remain attached to every tensorized rollout; the trainer
        applies the configured per-group weighting while sharing one backward
        pass and optimizer step across all groups.
        """
        if not groups:
            return []
        all_results = []
        excluded_total = 0
        spans: list[tuple[str, dict[str, Any], int]] = []
        for group_id, condition, items in groups:
            if not items:
                continue
            self._score_items(items)
            results = [item.to_rollout_result(self.actor_backend) for item in items]
            for item, result in zip(items, results):
                if hasattr(item, "_reward_components"):
                    result.reward_components = item._reward_components
                    result.trajectory.terminal_reward = item._terminal_reward
            for item, result in zip(items, results):
                self.buffer.append_result(group_id, condition, result)
                self._write_audit(group_id, result, item)
            valid_results = [result for item, result in zip(items, results) if not getattr(item, "excluded_from_update", False)]
            excluded_total += len(results) - len(valid_results)
            all_results.extend(valid_results)
            if valid_results:
                spans.append((str(group_id), condition, len(valid_results)))
        if not all_results:
            self.last_excluded_rollouts = excluded_total
            self.last_valid_rollouts = 0
            return []
        self.last_excluded_rollouts = excluded_total
        self.last_valid_rollouts = len(all_results)
        self.recompute_batches += 1
        self.recompute_requests += len(all_results)
        started = time.perf_counter()
        self.last_tensorize_recompute_seconds = 0.0
        chunk_size = self.recompute_chunk_size or len(all_results)
        if self.recompute_chunk_size:
            self.last_recompute_chunks = (len(all_results) + chunk_size - 1) // chunk_size
            cumulative = []
            cursor = 0
            for gid, _, count in spans:
                cumulative.append((cursor, cursor + count, gid)); cursor += count
            def tensorized_iter():
                for start in range(0, len(all_results), chunk_size):
                    chunk_started = time.perf_counter()
                    chunk = all_results[start:start + chunk_size]
                    chunk_rows = list(self.recompute_dispatch(chunk, chunk_size)) if self.recompute_dispatch is not None else tensorize_rollouts_batch(chunk, self.actor_backend)
                    self.last_unique_recompute_requests += int(getattr(self.actor_backend, "last_recompute_request_count", len(chunk_rows)))
                    self.last_tensorize_recompute_seconds += time.perf_counter() - chunk_started
                    for index, row in enumerate(chunk_rows):
                        absolute = start + index
                        row.group_id = next(gid for lo, hi, gid in cumulative if lo <= absolute < hi)
                        row.trajectory_weight = 1.0 / next(count for gid, _, count in spans if gid == row.group_id)
                    yield chunk_rows
            rows = None
        else:
            rows = tensorize_rollouts_batch(all_results, self.actor_backend)
            self.last_unique_recompute_requests = int(getattr(self.actor_backend, "last_recompute_request_count", len(all_results)))
            self.last_recompute_chunks = 1
            self.last_tensorize_recompute_seconds = time.perf_counter() - started
        grouped_rows = []
        offset = 0
        updates_meta = []
        for group_id, condition, count in spans:
            updates_meta.append((group_id, count))
            if rows is not None:
                group_rows = rows[offset:offset + count]
                for row in group_rows:
                    row.group_id = group_id
                grouped_rows.append((group_id, group_rows))
                offset += count
        before = int(getattr(self.trainer, "step", 0))
        started = time.perf_counter()
        if self.recompute_chunk_size and hasattr(self.trainer, "train_group_batch_chunked"):
            metric = self.trainer.train_group_batch_chunked(
                tensorized_iter(),
                gradient_sync=gradient_sync,
                total_rows=len(all_results),
            )
        else:
            metric = self.trainer.train_group_batch(grouped_rows, gradient_sync=gradient_sync)
        self.last_subtb_update_seconds = time.perf_counter() - started
        self.buffer.retire([group_id for group_id, _, _ in spans])
        steps = int(getattr(self.trainer, "step", before)) - before
        return [BatchSubTBUpdate(group_id, count, metric, steps if index == 0 else 0, self.last_tensorize_recompute_seconds, self.last_subtb_update_seconds) for index, (group_id, count) in enumerate(updates_meta)]
