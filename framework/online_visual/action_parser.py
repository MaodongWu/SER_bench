"""Strict parser for SER visual actions and answer/evidence segments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolAction:
    name: str
    bbox: tuple[float, float, float, float]
    label: str | None
    raw_json: str


@dataclass(frozen=True)
class ParsedSegment:
    text: str
    actions: tuple[ToolAction, ...]
    evidence: str | None
    answer: str | None
    has_tool_call: bool = False
    invalid_tool_call: bool = False
    tool_error: str | None = None


def _blocks(text: str, start: str, end: str) -> list[str]:
    return [value.strip() for value in re.findall(re.escape(start) + r"(.*?)" + re.escape(end), text, re.S)]


def _coerce_bbox(value: Any) -> tuple[float, float, float, float] | None:
    """Accept flat xyxy and the point-pair format used by CoF/DeepEyes data."""

    if not isinstance(value, list):
        return None
    if len(value) == 4 and all(not isinstance(item, (list, tuple)) for item in value):
        try:
            return tuple(float(item) for item in value)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    if len(value) == 2 and all(isinstance(item, (list, tuple)) and len(item) == 2 for item in value):
        try:
            return (
                float(value[0][0]),
                float(value[0][1]),
                float(value[1][0]),
                float(value[1][1]),
            )
        except (TypeError, ValueError):
            return None
    return None


def _extract_bboxes(arguments: Any) -> list[tuple[float, float, float, float]] | None:
    if not isinstance(arguments, dict):
        return None
    if "bboxes" in arguments:
        raw_bboxes = arguments["bboxes"]
        # Be tolerant of a single flat bbox under the plural key.
        single = _coerce_bbox(raw_bboxes)
        if single is not None:
            return [single]
        if not isinstance(raw_bboxes, list):
            return None
        values = [_coerce_bbox(item) for item in raw_bboxes]
        return [item for item in values if item is not None] if values and all(item is not None for item in values) else None
    raw_bbox = arguments.get("bbox_2d", arguments.get("bbox"))
    bbox = _coerce_bbox(raw_bbox)
    if bbox is not None:
        return [bbox]
    # Some CoF records use bbox_2d as a plural container of flat xyxy boxes.
    if isinstance(raw_bbox, list) and raw_bbox:
        values = [_coerce_bbox(item) for item in raw_bbox]
        if all(item is not None for item in values):
            return [item for item in values if item is not None]
    return None


def _parse_tool_actions(text: str, max_actions: int = 3) -> tuple[tuple[ToolAction, ...], bool, str | None]:
    actions: list[ToolAction] = []
    blocks = _blocks(text, "<tool_call>", "</tool_call>")
    if not blocks:
        # Do not silently reinterpret a truncated or malformed tool tag as a
        # direct answer. This is especially important under max-token
        # sampling, where the closing XML tag is often the last token lost.
        if "<tool_call" in text or "</tool_call>" in text:
            return (), True, "unterminated or malformed tool_call tag"
        return (), False, None
    if len(blocks) > max_actions:
        return (), True, f"tool call count exceeds max_actions={max_actions}"
    for block in blocks:
        try:
            payload = json.loads(block)
            name = str(payload.get("name", ""))
            arguments = payload.get("arguments", {})
            if name != "image_zoom_in_tool":
                return (), True, f"unsupported tool name: {name!r}"
            bboxes = _extract_bboxes(arguments)
            if not bboxes:
                return (), True, "missing or malformed bbox/bboxes/bbox_2d"
            labels = arguments.get("labels")
            label = arguments.get("label")
            if isinstance(labels, list) and len(labels) == len(bboxes):
                action_labels = [str(item) if item is not None else None for item in labels]
            else:
                action_labels = [str(label) if label is not None else None] * len(bboxes)
            actions.extend(
                ToolAction(name=name, bbox=bbox, label=action_label, raw_json=block)
                for bbox, action_label in zip(bboxes, action_labels)
            )
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (), True, f"invalid tool JSON: {exc}"
    if not actions:
        return (), True, "tool call contained no usable actions"
    if len(actions) > max_actions:
        return (), True, f"expanded action count exceeds max_actions={max_actions}"
    return tuple(actions), True, None


def parse_actions(text: str, max_actions: int = 3) -> tuple[ToolAction, ...]:
    """Parse supported tool-call variants, returning no actions on any error."""

    actions, _, _ = _parse_tool_actions(text, max_actions=max_actions)
    return actions


def parse_segment(text: str) -> ParsedSegment:
    evidence_blocks = _blocks(text, "<evidence>", "</evidence>")
    # Some SFT trajectories emitted the semantic alias ``</joint>`` for the
    # evidence closing tag. Accept it as a compatibility form; generation and
    # token spans are still audited using the original raw text.
    if not evidence_blocks:
        evidence_blocks = _blocks(text, "<evidence>", "</joint>")
    answer_blocks = _blocks(text, "<answer>", "</answer>")
    actions, has_tool_call, tool_error = _parse_tool_actions(text)
    return ParsedSegment(
        text=text,
        actions=actions,
        evidence=evidence_blocks[-1] if evidence_blocks else None,
        answer=answer_blocks[-1] if answer_blocks else None,
        has_tool_call=has_tool_call,
        invalid_tool_call=tool_error is not None,
        tool_error=tool_error,
    )


def tool_prompt(action_text: str) -> str:
    """Prompt after the environment edge; image placeholders are supplied separately."""

    return "The first image is the original global reference. The following images are returned crops in bbox order. Use them as supporting evidence; do not call another tool."


def answer_prompt() -> str:
    return "Using the original image and the crop evidence, write the complete final response as <think>...</think><answer>...</answer>. Think briefly about the evidence, then provide the answer. Do not call another tool."
