"""Batch actor rollout prototype for the SER speed path.

This module deliberately stops before reward scoring, policy recomputation and
SubTB tensorization. It batches the two policy stages while retaining SER's
existing parser and crop environment, making it safe to benchmark independently
of the formal trainer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Sequence

from PIL import Image

from .action_parser import parse_segment, tool_prompt
from .backends import BackendOutput, BatchGenerationBackend, BatchGenerationRequest
from .multimodal_tool_env import CropObservation, ImageZoomEnvironment
from .online_rollout import ACTION_STAGE_PROMPT, ANSWER_STAGE_PROMPT, TOOL_SCHEMA_PROMPT, RolloutResult, _image_message
from .trajectory import EdgeRecord, StateRecord, VisualTrajectory


@dataclass
class BatchRolloutItem:
    request_id: str
    image: Image.Image
    question: str
    reference: str
    action_messages: list[dict[str, Any]]
    action_output: BackendOutput
    choices: list[dict[str, Any]] = field(default_factory=list)
    answer_type: str = "open_ended"
    choices_source: str = "none"
    observations: list[CropObservation] = field(default_factory=list)
    stage2_messages: list[dict[str, Any]] | None = None
    stage2_output: BackendOutput | None = None
    action_kind: str = "direct"
    answer: str = ""
    evidence: str = ""
    failure_reason: str | None = None
    excluded_from_update: bool = False
    stage2_retry_attempted: bool = False
    stage2_raw_output: str = ""

    def to_rollout_result(self, backend: Any | None = None) -> RolloutResult:
        """Materialize the batch item into the canonical SER trajectory contract.

        Generation is batched, but downstream reward/tensorization code should
        not need a second trajectory representation.  Stage-2 evidence and
        answer retain the exact sampled response and token slices.
        """
        states = [StateRecord("initial", 0, 1, {"question": self.question})]
        edges: list[EdgeRecord] = []
        segments: list[dict[str, Any]] = []
        action_stop = len(self.action_output.token_ids)
        segments.append({"turn": 0, "stage": "action", "messages": self.action_messages,
                         "output": self.action_output, "parsed": parse_segment(self.action_output.text),
                         "token_span": (0, action_stop)})
        if self.action_kind == "direct":
            states.append(StateRecord("terminal", 1, 1, {"answer": self.answer}))
            edges.append(EdgeRecord("policy", 0, 1, (0, action_stop), "direct_answer"))
        else:
            states.append(StateRecord("action_committed", 1, 1, {"action_count": len(self.observations)}))
            edges.append(EdgeRecord("policy", 0, 1, (0, action_stop), "crop_batch"))
            states.append(StateRecord("tool_observed", 2, 1 + len(self.observations),
                                      {"crops": [observation.metadata() for observation in self.observations]}))
            edges.append(EdgeRecord("environment", 1, 2, None, "image_zoom_in_tool"))
            if self.stage2_output is not None and self.stage2_messages is not None:
                stage2 = self.stage2_output
                start = action_stop
                stop = start + len(stage2.token_ids)
                parsed = parse_segment(stage2.text)
                marker_name = "</evidence>" if "</evidence>" in stage2.text else ("</joint>" if "</joint>" in stage2.text else None)
                split = backend.split_response_at(stage2.token_ids, marker_name) if marker_name and backend is not None and hasattr(backend, "split_response_at") else None
                if split is None and marker_name and backend is not None and hasattr(backend, "split_response_text"):
                    split = backend.split_response_text(stage2.token_ids, stage2.text, marker_name)
                marker = stage2.text.find(marker_name) if marker_name else -1
                valid = (not parsed.has_tool_call and parsed.evidence is not None and parsed.answer is not None
                         and split is not None and marker >= 0 and 0 < split < len(stage2.token_ids))
                if valid:
                    evidence_ids = stage2.token_ids[:split]
                    answer_ids = stage2.token_ids[split:]
                    evidence_text = stage2.text[:marker + len(marker_name)]
                    answer_text = stage2.text[marker + len(marker_name):]
                    recompute_id = f"{self.request_id}:stage2"
                    segments.extend([
                        {"turn": 1, "stage": "answer", "messages": self.stage2_messages, "output": BackendOutput(evidence_text, evidence_ids, context=stage2.context),
                         "parsed": parse_segment(evidence_text), "token_span": (start, start + split), "recompute_id": recompute_id,
                         "recompute_token_ids": list(stage2.token_ids), "recompute_slice": (0, split)},
                        {"turn": 2, "stage": "answer", "messages": self.stage2_messages, "output": BackendOutput(answer_text, answer_ids, context=stage2.context),
                         "parsed": parse_segment(answer_text), "token_span": (start + split, stop), "recompute_id": recompute_id,
                         "recompute_token_ids": list(stage2.token_ids), "recompute_slice": (split, len(stage2.token_ids))},
                    ])
                    states.append(StateRecord("evidence_written", 3, 1 + len(self.observations), {"evidence": self.evidence}))
                    edges.append(EdgeRecord("policy", 2, 3, (start, start + split), "evidence"))
                    states.append(StateRecord("terminal", 4, 1 + len(self.observations), {"answer": self.answer}))
                    edges.append(EdgeRecord("policy", 3, 4, (start + split, stop), "answer"))
                elif not parsed.has_tool_call and parsed.answer is not None and stage2.token_ids:
                    # A crop-conditioned response that omits <evidence> is a
                    # sampled policy failure, not unusable data. Preserve the
                    # complete stage-2 response as an answer edge so RL can
                    # assign low evidence/format reward and learn from it.
                    states.append(StateRecord("terminal", 3, 1 + len(self.observations), {
                        "answer": self.answer,
                        "failure_reason": self.failure_reason or "missing_evidence",
                    }))
                    edges.append(EdgeRecord("policy", 2, 3, (start, stop), "answer", {
                        "warning": self.failure_reason or "missing_evidence",
                    }))
                    segments.append({"turn": 1, "stage": "answer", "messages": self.stage2_messages,
                                     "output": stage2, "parsed": parsed, "token_span": (start, stop)})
                else:
                    states.append(StateRecord("terminal", 3, 1 + len(self.observations), {"answer": self.answer, "failure_reason": self.failure_reason or "unable_to_split_answer_stage"}))
                    edges.append(EdgeRecord("policy", 2, 3, (start, stop), "invalid_answer_stage", {"error": self.failure_reason or "unable_to_split_answer_stage"}))
                    segments.append({"turn": 1, "stage": "answer", "messages": self.stage2_messages, "output": stage2, "parsed": parsed, "token_span": (start, stop)})
            else:
                states.append(StateRecord("terminal", 3, 1 + len(self.observations), {"answer": self.answer, "failure_reason": self.failure_reason or "missing_stage2_output"}))
                edges.append(EdgeRecord("environment", 2, 3, None, "invalid_answer_stage"))
        trajectory = VisualTrajectory(self.request_id, states, edges, metadata={"generation_protocol": "ergo_adapted_two_stage_one_shot_batch_crop", "failure_reason": self.failure_reason})
        trajectory.validate()
        return RolloutResult(trajectory, self.stage2_messages or self.action_messages, self.action_output.token_ids + (self.stage2_output.token_ids if self.stage2_output else []), segments, self.answer, self.evidence)


def _stage_messages(item: BatchRolloutItem) -> list[dict[str, Any]]:
    # Keep the exact two-user-turn protocol of OnlineVisualRollout.run():
    # original image/question first, then crop-only observations.  Do not
    # re-enable tools or concatenate the original into the crop turn.
    content: list[dict[str, Any]] = []
    content.extend({"type": "image", "image": observation.crop} for observation in item.observations)
    content.append({"type": "text", "text": "The first image is the original global reference. The following images are returned crops in bbox order. Use them as supporting evidence; do not call another tool."})
    return [
        {"role": "system", "content": ANSWER_STAGE_PROMPT},
        _image_message(item.image, item.question),
        {"role": "user", "content": content},
    ]


class BatchOnlineVisualRollout:
    """Batch action generation and one optional crop/stage-2 round."""

    def __init__(self, backend: BatchGenerationBackend, environment: ImageZoomEnvironment | None = None, max_crops: int = 3):
        self.backend = backend
        self.environment = environment or ImageZoomEnvironment(min_side=28, max_crops=max_crops)
        self.last_action_generation_seconds = 0.0
        self.last_stage2_generation_seconds = 0.0
        self.last_trajectory_materialization_seconds = 0.0
        self.last_action_batch_size = 0
        self.last_stage2_batch_size = 0
        self.last_stage2_retry_count = 0

    @staticmethod
    def _valid_stage2(output: BackendOutput, backend: Any) -> bool:
        parsed = parse_segment(output.text)
        if parsed.has_tool_call or parsed.invalid_tool_call or parsed.evidence is None or parsed.answer is None:
            return False
        marker_name = "</evidence>" if "</evidence>" in output.text else ("</joint>" if "</joint>" in output.text else None)
        split = backend.split_response_at(output.token_ids, marker_name) if marker_name and hasattr(backend, "split_response_at") else None
        if split is None and marker_name and hasattr(backend, "split_response_text"):
            split = backend.split_response_text(output.token_ids, output.text, marker_name)
        marker = output.text.find(marker_name) if marker_name else -1
        return split is not None and marker >= 0 and 0 < split < len(output.token_ids)

    def run_batch(self, rows: Sequence[dict[str, Any]]) -> list[BatchRolloutItem]:
        if not rows:
            return []
        requests: list[BatchGenerationRequest] = []
        for row in rows:
            image = row["image"].convert("RGB")
            messages = [
                {"role": "system", "content": ACTION_STAGE_PROMPT + "\n" + TOOL_SCHEMA_PROMPT},
                _image_message(image, str(row["question"])),
            ]
            requests.append(BatchGenerationRequest(str(row["id"]), messages, {"max_new_tokens": 192}))
        started = time.perf_counter()
        self.last_action_batch_size = len(requests)
        action_outputs = self.backend.generate_batch(requests)
        self.last_action_generation_seconds = time.perf_counter() - started
        if len(action_outputs) != len(rows):
            raise RuntimeError("batch backend returned an unexpected action count")
        items: list[BatchRolloutItem] = []
        crop_items: list[BatchRolloutItem] = []
        for row, request, output in zip(rows, requests, action_outputs):
            item = BatchRolloutItem(str(row["id"]), row["image"].convert("RGB"), str(row["question"]), str(row.get("reference", "")), request.messages, output, choices=list(row.get("choices", []) or []), answer_type=str(row.get("answer_type", "open_ended")), choices_source=str(row.get("choices_source", "none")))
            parsed = parse_segment(output.text)
            if parsed.invalid_tool_call:
                item.action_kind = "invalid"
                item.failure_reason = "invalid_tool_call"
            elif parsed.actions:
                observations = self.environment.execute(item.image, [action.bbox for action in parsed.actions], [action.label for action in parsed.actions])
                item.observations = observations
                item.action_kind = "crop_batch"
                crop_items.append(item)
            else:
                item.answer = parsed.answer or parsed.text.strip()
            items.append(item)
        if crop_items:
            stage_requests = [BatchGenerationRequest(item.request_id, _stage_messages(item), {"max_new_tokens": 512}) for item in crop_items]
            started = time.perf_counter()
            self.last_stage2_batch_size = len(stage_requests)
            stage_outputs = self.backend.generate_batch(stage_requests)
            self.last_stage2_generation_seconds = time.perf_counter() - started
            if len(stage_outputs) != len(crop_items):
                raise RuntimeError("batch backend returned an unexpected stage-2 count")
            # A malformed answer-stage response is recoverable. Retry only the
            # affected requests once, preserving batch efficiency for the
            # normal path and preventing one bad sample from poisoning update.
            retry_indices = [i for i, output in enumerate(stage_outputs) if not self._valid_stage2(output, self.backend)]
            if retry_indices:
                retry_outputs = self.backend.generate_batch([stage_requests[i] for i in retry_indices])
                self.last_stage2_retry_count = len(retry_indices)
                for i, output in zip(retry_indices, retry_outputs):
                    stage_outputs[i] = output
                    crop_items[i].stage2_retry_attempted = True
            for item, request, output in zip(crop_items, stage_requests, stage_outputs):
                item.stage2_messages = request.messages
                item.stage2_output = output
                item.stage2_raw_output = output.text
                parsed = parse_segment(output.text)
                if parsed.has_tool_call or parsed.invalid_tool_call:
                    item.failure_reason = "invalid_tool_call"
                elif parsed.answer is None:
                    item.failure_reason = "incomplete_answer_stage"
                elif parsed.evidence is None:
                    item.failure_reason = "missing_evidence"
                    item.answer = parsed.answer or ""
                else:
                    item.evidence = parsed.evidence or ""
                    item.answer = parsed.answer or ""
                if item.failure_reason not in (None, "missing_evidence"):
                    item.excluded_from_update = True
        return items
