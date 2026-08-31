"""Adapter boundary between upstream rollout engines and SER visual states."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from PIL import Image

from .multimodal_tool_env import CropObservation, ImageZoomEnvironment


class MultimodalBackend(Protocol):
    def generate(self, *, messages: list[dict[str, Any]], images: list[Image.Image], **kwargs: Any) -> Any:
        """Generate one policy segment with the supplied multimodal context."""


@dataclass
class ToolTurn:
    raw_output: Any
    observations: list[CropObservation]


class OnlineVisualRolloutAdapter:
    """Small orchestration boundary; distributed scheduling stays in verl."""

    def __init__(self, backend: MultimodalBackend, environment: ImageZoomEnvironment | None = None):
        self.backend = backend
        self.environment = environment or ImageZoomEnvironment()

    def execute_zoom_and_reinject(self, *, original: Image.Image, messages: list[dict[str, Any]], bboxes: list[list[float]], labels: list[str | None] | None = None, **generation_kwargs: Any) -> ToolTurn:
        observations = self.environment.execute(original, bboxes, labels)
        multimodal = self.environment.build_multimodal_observation(original, observations)
        next_messages = [
            *messages,
            {
                "role": "user",
                "content": "The original image remains the global reference. The following crop views are evidence from the listed locations in the original image.",
            },
        ]
        output = self.backend.generate(
            messages=next_messages,
            images=multimodal["multi_modal_data"]["image"],
            image_metadata=multimodal["image_metadata"],
            **generation_kwargs,
        )
        return ToolTurn(raw_output=output, observations=observations)
