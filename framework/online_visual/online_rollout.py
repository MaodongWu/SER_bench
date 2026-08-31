"""Online visual rollout with DeepEyes-compatible image reinjection."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

from PIL import Image

from .action_parser import ParsedSegment, answer_prompt, parse_segment, tool_prompt
from .backends import BackendOutput, GenerationBackend
from .multimodal_tool_env import CropObservation, ImageZoomEnvironment
from .reward_adapter import RewardComponents, compose_terminal_reward
from .trajectory import EdgeRecord, StateRecord, VisualTrajectory


SER_BASE_PROMPT = """The original full image is the global reference. If you use a crop, use the returned crops as supporting evidence. For a direct answer use only <think>...</think><answer>...</answer>. For a crop answer use <evidence>...</evidence>, <think>...</think>, <answer>...</answer> in that order."""

ACTION_STAGE_PROMPT = SER_BASE_PROMPT + """
You may perform at most one crop round.
For a crop answer, use the single allowed crop round to emit at most three complete image_zoom_in_tool calls consecutively in this one assistant response as one batch, then stop. If one region is sufficient, emit only one call. Never emit more than three calls, and never split a call across responses. Do not wait for a crop observation before submitting another region, and do not emit evidence or answer in the action response. After this batch is executed, no further crop round or tool action is allowed for this question.
Use only this exact tool-call protocol; do not invent another tool name:
<tool_call>{\"name\":\"image_zoom_in_tool\",\"arguments\":{\"bbox_2d\":[x1,y1,x2,y2],\"label\":\"optional object\"}}</tool_call>
The bbox is [x1,y1,x2,y2] in original-image pixel coordinates. If multiple regions are needed, repeat this exact complete tool-call block consecutively in the same response, up to three calls total.
"""

ANSWER_STAGE_PROMPT = SER_BASE_PROMPT + """
The single crop round has already been completed and all requested crop observations
are now available. This is the root-only final answering stage: answer the original
question directly using the original image and the returned crops as evidence.
Do not plan, request, or execute another crop. Do not output <tool_call>,
image_zoom_in_tool, or any other tool/action. Output exactly one response in this
order: <evidence>...</evidence>, <think>...</think>, <answer>...</answer>.
"""

TOOL_SCHEMA_PROMPT = """You are provided with function signatures within <tools></tools> XML tags:
<tools>
{\"type\":\"function\",\"function\":{\"name\":\"image_zoom_in_tool\",\"description\":\"Zoom in on a specific region of an image by cropping it based on a bounding box (bbox_2d) and an optional object label.\",\"parameters\":{\"type\":\"object\",\"properties\":{\"bbox_2d\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"minItems\":4,\"maxItems\":4,\"description\":\"The bounding box [x1,y1,x2,y2] in original-image pixels.\"},\"label\":{\"type\":\"string\",\"description\":\"Optional object label.\"}},\"required\":[\"bbox_2d\"]}}}
</tools>
For a function call, return a JSON object with the function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{\"name\":\"image_zoom_in_tool\",\"arguments\":{\"bbox_2d\":[x1,y1,x2,y2],\"label\":\"object name\"}}
</tool_call>"""


@dataclass
class RolloutResult:
    trajectory: VisualTrajectory
    messages: list[dict[str, Any]]
    generated_token_ids: list[int]
    segments: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    evidence: str = ""
    reward_components: RewardComponents | None = None


def _audit_segment(segment: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-safe generation/parser evidence for rollout auditing."""

    output = segment["output"]
    parsed = segment["parsed"]
    return {
        "turn": int(segment["turn"]),
        "token_span": list(segment["token_span"]),
        "token_count": len(output.token_ids),
        "raw_output": output.text,
        "has_tool_call": bool(parsed.has_tool_call),
        "invalid_tool_call": bool(parsed.invalid_tool_call),
        "tool_error": parsed.tool_error,
        "actions": [
            {
                "name": action.name,
                "bbox": list(action.bbox),
                "label": action.label,
            }
            for action in parsed.actions
        ],
        "has_evidence": parsed.evidence is not None,
        "has_answer": parsed.answer is not None,
    }


def _image_message(image: Image.Image, text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": text}]}


class OnlineVisualRollout:
    def __init__(
        self,
        backend: GenerationBackend,
        environment: ImageZoomEnvironment | None = None,
        max_turns: int = 2,
        max_new_tokens: int = 256,
        action_max_new_tokens: int | None = None,
        answer_max_new_tokens: int | None = None,
        max_crops: int = 3,
        require_crop_first: bool = False,
        generation_kwargs: dict[str, Any] | None = None,
    ):
        self.backend = backend
        self.environment = environment or ImageZoomEnvironment(min_side=28, max_crops=max_crops)
        self.max_turns = max_turns
        self.max_new_tokens = max_new_tokens
        self.action_max_new_tokens = action_max_new_tokens or max_new_tokens
        self.answer_max_new_tokens = answer_max_new_tokens or max_new_tokens
        self.require_crop_first = require_crop_first
        self.generation_kwargs = dict(generation_kwargs or {})

    def _generate(self, messages: list[dict[str, Any]], max_new_tokens: int | None = None, **kwargs: Any) -> BackendOutput:
        budget = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        generation_kwargs = dict(self.generation_kwargs)
        generation_kwargs.update(kwargs)
        return self.backend.generate(messages, max_new_tokens=budget, **generation_kwargs)

    def _legacy_run(self, sample_id: str, image: Image.Image, question: str, reference: str, reward_fn: Callable[..., RewardComponents] | None = None) -> RolloutResult:
        original = image.convert("RGB")
        system_prompt = SER_BASE_PROMPT
        if self.require_crop_first:
            system_prompt += "\n" + TOOL_SCHEMA_PROMPT + (
                "\nFor this trajectory validation, you MUST call image_zoom_in_tool first. "
                "Your next response must contain a valid <tool_call> and must not contain "
                "<answer>. Do not answer directly before observing the crop."
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            _image_message(original, question),
        ]
        states = [StateRecord("initial", 0, 1, {"question": question})]
        edges: list[EdgeRecord] = []
        segments: list[dict[str, Any]] = []
        generated_ids: list[int] = []
        total_tokens = 0
        answer = ""
        evidence = ""
        crop_images: list[Image.Image] = []
        final_parsed: ParsedSegment | None = None
        invalid_bbox = False
        failure_reason: str | None = None

        for turn in range(self.max_turns + 1):
            output = self._generate(messages)
            parsed = parse_segment(output.text)
            start, stop = total_tokens, total_tokens + len(output.token_ids)
            generated_ids.extend(output.token_ids)
            total_tokens = stop
            segments.append({"turn": turn, "messages": messages.copy(), "output": output, "parsed": parsed, "token_span": (start, stop)})

            if parsed.invalid_tool_call:
                # A tool tag that cannot be parsed is a policy protocol
                # failure, never a direct answer.  Preserve its generated
                # tokens as a policy edge, then close with a zero-log-prob
                # invalid environment transition and hard-floor reward.
                failure_reason = "invalid_tool_call"
                states.append(StateRecord(
                    "action_committed",
                    len(states),
                    1 + len(crop_images),
                    {"action_count": 0, "tool_error": parsed.tool_error},
                ))
                edges.append(EdgeRecord("policy", states[-2].index, states[-1].index, (start, stop), "invalid_tool_call", {"error": parsed.tool_error or "unknown"}))
                terminal_index = len(states)
                states.append(StateRecord(
                    "terminal",
                    terminal_index,
                    1 + len(crop_images),
                    {"answer": answer, "failure_reason": failure_reason, "tool_error": parsed.tool_error},
                ))
                edges.append(EdgeRecord(
                    "environment",
                    states[-2].index,
                    terminal_index,
                    None,
                    "invalid_tool_call",
                    {"error": parsed.tool_error or "unknown"},
                ))
                final_parsed = parsed
                break

            if not parsed.actions:
                if states[-1].kind == "initial" and self.require_crop_first:
                    # A direct answer violates this validation condition but
                    # must remain a valid, auditable on-policy trajectory. Do
                    # not abort the whole grouped batch; assign the terminal
                    # hard floor below and let the next rollout continue.
                    failure_reason = "crop_required_but_direct_answer"
                    terminal_index = len(states)
                    states.append(StateRecord(
                        "terminal",
                        terminal_index,
                        1 + len(crop_images),
                        {"answer": parsed.answer or parsed.text.strip(), "failure_reason": failure_reason},
                    ))
                    edges.append(EdgeRecord(
                        "policy",
                        states[-2].index,
                        terminal_index,
                        (start, stop),
                        "direct_answer_when_crop_required",
                    ))
                    answer = parsed.answer or parsed.text.strip()
                    final_parsed = parsed
                    break
                if parsed.evidence is not None:
                    evidence = parsed.evidence
                if parsed.answer is not None:
                    answer = parsed.answer
                elif not answer:
                    answer = parsed.text.strip()
                if states[-1].kind == "initial":
                    edges.append(EdgeRecord("policy", 0, 1, (start, stop), "direct_answer"))
                elif states[-1].kind == "tool_observed":
                    states.append(StateRecord("evidence_written", len(states), 1 + len(crop_images), {"evidence": evidence}))
                    edges.append(EdgeRecord("policy", states[-2].index, states[-1].index, (start, stop), "evidence"))
                    if parsed.answer is not None:
                        # Match the SFT protocol: evidence, think, and answer
                        # arrive in one assistant generation. Keep two semantic
                        # states for SubTB while preserving the shared token
                        # span produced by this single policy edge.
                        terminal_index = len(states)
                        states.append(StateRecord("terminal", terminal_index, 1 + len(crop_images), {"answer": answer}))
                        edges.append(EdgeRecord("policy", states[-2].index, terminal_index, (start, stop), "answer"))
                        final_parsed = parsed
                        break
                    messages.append({"role": "assistant", "content": output.text})
                    messages.append({"role": "user", "content": [{"type": "text", "text": answer_prompt()}]})
                    continue
                elif states[-1].kind == "evidence_written":
                    answer = parsed.answer or parsed.text.strip()
                    edges.append(EdgeRecord("policy", states[-1].index, states[-1].index + 1, (start, stop), "answer"))
                final_parsed = parsed
                break

            actions = parsed.actions
            if states[-1].kind == "tool_observed":
                # Once an observation has been injected, the next policy edge
                # must write evidence (and then the terminal answer). A second
                # tool call is an invalid protocol action, not another crop
                # round; close it with an auditable hard-floor reward.
                failure_reason = "repeated_tool_call_after_crop"
                terminal_index = len(states)
                states.append(StateRecord(
                    "terminal",
                    terminal_index,
                    1 + len(crop_images),
                    {"answer": answer, "failure_reason": failure_reason},
                ))
                edges.append(EdgeRecord(
                    "policy",
                    states[-2].index,
                    terminal_index,
                    (start, stop),
                    "repeated_tool_call_after_crop",
                    {"error": "tool calls are disabled after crop observation"},
                ))
                final_parsed = parsed
                break
            states.append(StateRecord("action_committed", len(states), 1 + len(crop_images), {"action_count": len(actions)}))
            edges.append(EdgeRecord("policy", states[-2].index, states[-1].index, (start, stop), "crop_batch"))
            try:
                observations = self.environment.execute(
                    original,
                    [action.bbox for action in actions],
                    [action.label for action in actions],
                )
            except ValueError as exc:
                # An invalid model-produced bbox is an environment outcome,
                # not a reason to crash the whole on-policy batch.  Close the
                # trajectory with a zero-log-prob invalid-action transition;
                # the terminal reward receives an explicit penalty below.
                invalid_bbox = True
                failure_reason = "invalid_bbox"
                terminal_index = len(states)
                states.append(StateRecord(
                    "terminal",
                    terminal_index,
                    1 + len(crop_images),
                    {"invalid_bbox": str(exc), "answer": answer},
                ))
                edges.append(EdgeRecord(
                    "environment",
                    states[-2].index,
                    terminal_index,
                    None,
                    "invalid_image_zoom_in_tool",
                    {"error": str(exc)},
                ))
                final_parsed = parsed
                break
            crop_images = [item.crop for item in observations]
            states.append(StateRecord("tool_observed", len(states), 1 + len(crop_images), {"crops": [item.metadata() for item in observations]}))
            edges.append(EdgeRecord("environment", states[-2].index, states[-1].index, None, "image_zoom_in_tool"))
            messages.append({"role": "assistant", "content": output.text})
            content: list[dict[str, Any]] = [{"type": "image", "image": original}]
            content.extend({"type": "image", "image": item.crop} for item in observations)
            content.append({"type": "text", "text": tool_prompt(output.text)})
            messages.append({"role": "user", "content": content})

        if not states or states[-1].kind != "terminal":
            # The policy may spend the whole turn budget requesting more
            # crops.  There is no answer token span to attach to a synthetic
            # terminal transition in that case.  Remove the final
            # unconsumed observation and close with a zero-log-prob failure
            # edge, so malformed rollouts remain auditable and cannot abort
            # the whole on-policy batch.
            terminal_index = len(states)
            has_terminal_policy_edge = bool(
                edges
                and edges[-1].kind == "policy"
                and edges[-1].target_index == terminal_index
            )
            if not has_terminal_policy_edge:
                failure_reason = failure_reason or "max_turns_exceeded_without_terminal_answer"
            if states[-1].kind == "tool_observed":
                states.pop()
                if edges and edges[-1].kind == "environment":
                    edges.pop()
            terminal_index = len(states)
            states.append(StateRecord(
                "terminal",
                terminal_index,
                1 + len(crop_images),
                {"answer": answer, "failure_reason": failure_reason},
            ))
            # Direct-answer and evidence-written paths already created their
            # final policy edge with target_index == terminal_index before
            # this terminal state existed.  Only the max-turn crop path needs
            # a new zero-log-probability failure edge.
            if not has_terminal_policy_edge:
                edges.append(EdgeRecord(
                    "environment",
                    terminal_index - 1,
                    terminal_index,
                    None,
                    "invalid_rollout_terminal",
                    {"reason": failure_reason},
                ))
        trajectory = VisualTrajectory(
            sample_id=sample_id,
            states=states,
            edges=edges,
            metadata={
                "turns": len(segments),
                "original_size": list(original.size),
                "failure_reason": failure_reason,
                "reward_hard_floor": failure_reason is not None,
                "audit_segments": [_audit_segment(segment) for segment in segments],
            },
        )
        trajectory.validate()
        components = None
        if reward_fn:
            try:
                components = reward_fn(
                    question=question,
                    reference=reference,
                    answer=answer,
                    evidence=evidence,
                    images=[original, *crop_images],
                )
            except Exception as exc:
                # A transient external judge failure must not desynchronize a
                # DDP on-policy batch. Keep the rollout auditable and assign a
                # hard-floor reward; the judge error is not treated as a
                # successful answer.
                failure_reason = "external_judge_error"
                trajectory.metadata["failure_reason"] = failure_reason
                trajectory.metadata["judge_error"] = f"{type(exc).__name__}: {exc}"
                trajectory.metadata["reward_hard_floor"] = True
                # Keep the rollout in the on-policy batch. A judge outage is
                # a hard-floor terminal outcome, not a process-fatal error.
                components = RewardComponents(answer=0.0, evidence=0.0, format=0.0)
        if components is not None and invalid_bbox:
            components = replace(components, invalid_bbox=-0.5)
        # A malformed protocol/bbox is an invalid action outcome, not a
        # merely low-quality answer.  Keep the judge components for audit but
        # prevent them from being rescued by a high answer score.
        trajectory.terminal_reward = 1e-4 if failure_reason is not None else (compose_terminal_reward(components) if components else None)
        return RolloutResult(trajectory=trajectory, messages=messages, generated_token_ids=generated_ids, segments=segments, answer=answer, evidence=evidence, reward_components=components)

    def run(self, sample_id: str, image: Image.Image, question: str, reference: str, reward_fn: Callable[..., RewardComponents] | None = None) -> RolloutResult:
        """Run one-shot batch crop as two hard-separated generation stages.

        Stage 1 chooses direct answer or one batch of crops. Stage 2 is an
        answer-only generation with no action loop. A valid stage-2 response
        is split at ``</evidence>`` into two policy edges so semantic SubTB
        still sees tool_observed -> evidence_written -> terminal.
        """
        original = image.convert("RGB")
        initial_messages: list[dict[str, Any]] = [
            {"role": "system", "content": ACTION_STAGE_PROMPT},
            _image_message(original, question),
        ]
        states = [StateRecord("initial", 0, 1, {"question": question})]
        edges: list[EdgeRecord] = []
        segments: list[dict[str, Any]] = []
        generated_ids: list[int] = []
        answer = ""
        evidence = ""
        crop_images: list[Image.Image] = []
        failure_reason: str | None = None
        invalid_bbox = False
        message_history: list[dict[str, Any]] = initial_messages

        def add_segment(
            turn: int,
            messages: list[dict[str, Any]],
            output: BackendOutput,
            parsed: ParsedSegment,
            span: tuple[int, int],
            *,
            recompute_id: str | None = None,
            recompute_token_ids: list[int] | None = None,
            recompute_slice: tuple[int, int] | None = None,
        ) -> None:
            record = {
                "turn": turn,
                "stage": "action" if turn == 0 else "answer",
                "messages": messages.copy(),
                "output": output,
                "parsed": parsed,
                "token_span": span,
            }
            if recompute_id is not None:
                record.update(
                    recompute_id=recompute_id,
                    recompute_token_ids=list(recompute_token_ids or output.token_ids),
                    recompute_slice=recompute_slice or (0, len(recompute_token_ids or output.token_ids)),
                )
            segments.append(record)

        def finish() -> RolloutResult:
            trajectory = VisualTrajectory(
                sample_id=sample_id,
                states=states,
                edges=edges,
                metadata={
                    "turns": len(segments),
                    "generation_protocol": "ergo_adapted_two_stage_one_shot_batch_crop",
                    "original_size": list(original.size),
                    "failure_reason": failure_reason,
                    "reward_hard_floor": failure_reason is not None,
                    "audit_segments": [_audit_segment(segment) for segment in segments],
                },
            )
            trajectory.validate()
            components = None
            if reward_fn:
                try:
                    components = reward_fn(
                        question=question,
                        reference=reference,
                        answer=answer,
                        evidence=evidence,
                        images=[original, *crop_images],
                    )
                except Exception as exc:
                    nonlocal_failure = "external_judge_error"
                    trajectory.metadata["failure_reason"] = nonlocal_failure
                    trajectory.metadata["judge_error"] = f"{type(exc).__name__}: {exc}"
                    trajectory.metadata["reward_hard_floor"] = True
                    components = RewardComponents(answer=0.0, evidence=0.0, format=0.0)
                    # The local variable is intentionally updated for reward
                    # only; the serialized metadata above is authoritative.
            if components is not None and invalid_bbox:
                components = replace(components, invalid_bbox=-0.5)
            trajectory.terminal_reward = 1e-4 if trajectory.metadata.get("failure_reason") else (compose_terminal_reward(components) if components else None)
            return RolloutResult(trajectory=trajectory, messages=message_history, generated_token_ids=generated_ids, segments=segments, answer=answer, evidence=evidence, reward_components=components)

        # Stage 1: direct answer or one batch action. There is no second
        # action turn, regardless of what the model emits later.
        stage1 = self._generate(initial_messages, max_new_tokens=self.action_max_new_tokens)
        start, stop = 0, len(stage1.token_ids)
        generated_ids.extend(stage1.token_ids)
        parsed1 = parse_segment(stage1.text)
        add_segment(0, initial_messages, stage1, parsed1, (start, stop))

        if parsed1.invalid_tool_call and not parsed1.actions:
            failure_reason = "invalid_tool_call"
            states.append(StateRecord("action_committed", 1, 1, {"action_count": 0, "tool_error": parsed1.tool_error}))
            edges.append(EdgeRecord("policy", 0, 1, (start, stop), "invalid_tool_call", {"error": parsed1.tool_error or "unknown"}))
            states.append(StateRecord("terminal", 2, 1, {"answer": "", "failure_reason": failure_reason}))
            edges.append(EdgeRecord("environment", 1, 2, None, "invalid_tool_call", {"error": parsed1.tool_error or "unknown"}))
            return finish()

        if not parsed1.actions:
            if self.require_crop_first:
                failure_reason = "crop_required_but_direct_answer"
            answer = parsed1.answer or parsed1.text.strip()
            states.append(StateRecord("terminal", 1, 1, {"answer": answer, "failure_reason": failure_reason}))
            edges.append(EdgeRecord("policy", 0, 1, (start, stop), "direct_answer"))
            return finish()

        if parsed1.evidence is not None or parsed1.answer is not None:
            failure_reason = "action_stage_mixed_with_final_output"
            states.append(StateRecord("action_committed", 1, 1, {"action_count": len(parsed1.actions), "error": failure_reason}))
            edges.append(EdgeRecord("policy", 0, 1, (start, stop), "crop_batch", {"error": failure_reason}))
            states.append(StateRecord("terminal", 2, 1, {"answer": "", "failure_reason": failure_reason}))
            edges.append(EdgeRecord("environment", 1, 2, None, "invalid_action_stage", {"error": failure_reason}))
            return finish()

        states.append(StateRecord("action_committed", 1, 1, {"action_count": len(parsed1.actions)}))
        edges.append(EdgeRecord("policy", 0, 1, (start, stop), "crop_batch"))
        try:
            observations = self.environment.execute(original, [action.bbox for action in parsed1.actions], [action.label for action in parsed1.actions])
        except ValueError as exc:
            invalid_bbox = True
            failure_reason = "invalid_bbox"
            states.append(StateRecord("terminal", 2, 1, {"invalid_bbox": str(exc), "answer": "", "failure_reason": failure_reason}))
            edges.append(EdgeRecord("environment", 1, 2, None, "invalid_image_zoom_in_tool", {"error": str(exc)}))
            return finish()
        crop_images = [item.crop for item in observations]
        states.append(StateRecord("tool_observed", 2, 1 + len(crop_images), {"crops": [item.metadata() for item in observations]}))
        edges.append(EdgeRecord("environment", 1, 2, None, "image_zoom_in_tool"))

        # Stage 2: new answer-only protocol. The action-stage system message
        # is replaced, so the model is no longer in an action-capable state.
        answer_messages: list[dict[str, Any]] = [
            {"role": "system", "content": ANSWER_STAGE_PROMPT},
            _image_message(original, question),
        ]
        # Match the V3 SFT observation text. The original image is already in
        # the preceding user turn; only returned crops are injected here.
        answer_content: list[dict[str, Any]] = []
        answer_content.extend({"type": "image", "image": crop} for crop in crop_images)
        answer_content.append({"type": "text", "text": "The first image is the original global reference. The following images are returned crops in bbox order. Use them as supporting evidence; do not call another tool."})
        answer_messages.append({"role": "user", "content": answer_content})
        message_history = answer_messages
        stage2 = self._generate(answer_messages, max_new_tokens=self.answer_max_new_tokens)
        s2_start = stop
        stage2_retry_attempted = False

        def stage2_valid(candidate: BackendOutput) -> bool:
            parsed = parse_segment(candidate.text)
            if parsed.has_tool_call or parsed.invalid_tool_call:
                return False
            if parsed.evidence is None or parsed.answer is None:
                return False
            marker_name = "</evidence>" if "</evidence>" in candidate.text else ("</joint>" if "</joint>" in candidate.text else None)
            if marker_name is None:
                return False
            split = self.backend.split_response_at(candidate.token_ids, marker_name) if hasattr(self.backend, "split_response_at") else None
            if split is None and hasattr(self.backend, "split_response_text"):
                split = self.backend.split_response_text(candidate.token_ids, candidate.text, marker_name)
            return split is not None and 0 < split < len(candidate.token_ids)

        # Random on-policy sampling can occasionally violate the stage-2
        # protocol even after SFT. Retry only the affected trajectory once;
        # keep the retry local so one malformed sample cannot poison a group.
        if not stage2_valid(stage2):
            stage2_retry_attempted = True
            retry = self._generate(answer_messages, max_new_tokens=self.answer_max_new_tokens)
            if stage2_valid(retry):
                stage2 = retry

        s2_stop = s2_start + len(stage2.token_ids)
        generated_ids.extend(stage2.token_ids)
        parsed2 = parse_segment(stage2.text)
        marker_name = "</evidence>" if "</evidence>" in stage2.text else ("</joint>" if "</joint>" in stage2.text else None)
        evidence_end = stage2.text.find(marker_name) if marker_name else -1
        has_complete = stage2_valid(stage2)
        if parsed2.has_tool_call or parsed2.invalid_tool_call:
            failure_reason = "tool_call_in_answer_stage"
        elif not has_complete:
            failure_reason = "incomplete_answer_stage"

        if has_complete:
            evidence = parsed2.evidence or ""
            answer = parsed2.answer or ""
            split_index = self.backend.split_response_at(stage2.token_ids, marker_name) if marker_name and hasattr(self.backend, "split_response_at") else None
            if split_index is None and hasattr(self.backend, "split_response_text"):
                split_index = self.backend.split_response_text(stage2.token_ids, stage2.text, marker_name)
            if split_index is None or evidence_end < 0 or split_index <= 0 or split_index >= len(stage2.token_ids):
                failure_reason = "unable_to_split_answer_stage"
            else:
                evidence_ids = stage2.token_ids[:split_index]
                answer_ids = stage2.token_ids[split_index:]
                evidence_text = stage2.text[: evidence_end + len(marker_name)]
                answer_text = stage2.text[evidence_end + len(marker_name):]
                evidence_output = BackendOutput(text=evidence_text, token_ids=evidence_ids, token_log_probs=None, context=stage2.context)
                answer_output = BackendOutput(text=answer_text, token_ids=answer_ids, token_log_probs=None, context=stage2.context)
                # Stage 2 was sampled as one continuous assistant response.
                # Both semantic edges therefore share one exact-context
                # recomputation and select token/hidden-state slices from it.
                # Never reconstruct the answer suffix as a new assistant turn:
                # that would inject im_end/im_start role tokens which were not
                # present in the sampled trajectory.
                stage2_recompute_id = f"{sample_id}:stage2"
                add_segment(
                    1,
                    answer_messages,
                    evidence_output,
                    ParsedSegment(evidence_text, (), parsed2.evidence, None),
                    (s2_start, s2_start + split_index),
                    recompute_id=stage2_recompute_id,
                    recompute_token_ids=stage2.token_ids,
                    recompute_slice=(0, split_index),
                )
                add_segment(
                    2,
                    answer_messages,
                    answer_output,
                    ParsedSegment(answer_text, (), None, parsed2.answer),
                    (s2_start + split_index, s2_stop),
                    recompute_id=stage2_recompute_id,
                    recompute_token_ids=stage2.token_ids,
                    recompute_slice=(split_index, len(stage2.token_ids)),
                )
                states.append(StateRecord("evidence_written", 3, 1 + len(crop_images), {"evidence": evidence}))
                edges.append(EdgeRecord("policy", 2, 3, (s2_start, s2_start + split_index), "evidence"))
                states.append(StateRecord("terminal", 4, 1 + len(crop_images), {"answer": answer}))
                edges.append(EdgeRecord("policy", 3, 4, (s2_start + split_index, s2_stop), "answer"))
                result = finish()
                result.trajectory.metadata["stage2_retry_attempted"] = stage2_retry_attempted
                return result

        # Keep malformed answer-stage output auditable as one failed policy
        # edge; it must never be interpreted as a second action round.
        add_segment(1, answer_messages, stage2, parsed2, (s2_start, s2_stop))
        states.append(StateRecord("terminal", 3, 1 + len(crop_images), {"answer": answer, "failure_reason": failure_reason}))
        edges.append(EdgeRecord("policy", 2, 3, (s2_start, s2_stop), "invalid_answer_stage", {"error": failure_reason}))
        result = finish()
        result.trajectory.metadata["stage2_retry_attempted"] = stage2_retry_attempted
        return result
