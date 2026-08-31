"""Dynamic image tool environment for online VLM rollouts.

The environment performs only the deterministic transition. It does not score
the answer and it does not choose a crop. The Qwen policy emits the bbox; this
module validates it, crops the original image, and returns an observation that
keeps the original image as the global reference.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from PIL import Image


@dataclass(frozen=True)
class CropObservation:
    original_size: tuple[int, int]
    bbox: tuple[int, int, int, int]
    crop: Image.Image
    relative_position: str
    label: str | None = None
    bbox_repaired: bool = False

    def metadata(self) -> dict[str, Any]:
        return {
            "bbox": list(self.bbox),
            "original_size": list(self.original_size),
            "relative_position": self.relative_position,
            "label": self.label,
            "bbox_repaired": self.bbox_repaired,
        }


class ImageZoomEnvironment:
    """Execute model-produced bbox actions without adding policy probability."""

    def __init__(self, min_side: int = 8, max_crops: int = 3):
        self.min_side = int(min_side)
        self.max_crops = int(max_crops)

    @staticmethod
    def _position(bbox: tuple[int, int, int, int], size: tuple[int, int]) -> str:
        x1, y1, x2, y2 = bbox
        width, height = size
        cx = (x1 + x2) / 2 / max(width, 1)
        cy = (y1 + y2) / 2 / max(height, 1)
        horizontal = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "center"
        vertical = "top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "middle"
        return f"{vertical}-{horizontal}"

    def _clamp_bbox(self, bbox: Iterable[float], size: tuple[int, int]) -> tuple[tuple[int, int, int, int], bool]:
        values = list(bbox)
        if len(values) != 4:
            raise ValueError("bbox must contain [x1, y1, x2, y2]")
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("bbox coordinates must be finite numbers")
        width, height = size
        raw = tuple(int(round(float(value))) for value in values)
        x1, y1, x2, y2 = raw
        x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
        y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
        repaired = (x1, y1, x2, y2) != raw

        # Model-generated coordinates are continuous numeric actions. Clip
        # them to the image and add the smallest possible context when a
        # nearly-point bbox is emitted, instead of turning that action into a
        # process-level failure. The original bbox remains in the audit via
        # the policy segment; the observation records the repaired bbox.
        min_width = min(self.min_side, width)
        min_height = min(self.min_side, height)
        if x2 - x1 < min_width:
            center = (x1 + x2) / 2.0
            x1 = max(0, min(width - min_width, int(round(center - min_width / 2))))
            x2 = x1 + min_width
            repaired = True
        if y2 - y1 < min_height:
            center = (y1 + y2) / 2.0
            y1 = max(0, min(height - min_height, int(round(center - min_height / 2))))
            y2 = y1 + min_height
            repaired = True
        return (x1, y1, x2, y2), repaired

    def execute(self, image: Image.Image, bboxes: Iterable[Iterable[float]], labels: Iterable[str | None] | None = None) -> list[CropObservation]:
        bbox_list = list(bboxes)
        if not bbox_list:
            raise ValueError("at least one bbox is required for crop_batch")
        if len(bbox_list) > self.max_crops:
            raise ValueError(f"crop_batch allows at most {self.max_crops} crops")
        label_list = list(labels) if labels is not None else [None] * len(bbox_list)
        if len(label_list) != len(bbox_list):
            raise ValueError("labels and bboxes must have the same length")
        original = image.convert("RGB")
        observations = []
        for raw_bbox, label in zip(bbox_list, label_list):
            bbox, bbox_repaired = self._clamp_bbox(raw_bbox, original.size)
            observations.append(
                CropObservation(
                    original_size=original.size,
                    bbox=bbox,
                    crop=original.crop(bbox),
                    relative_position=self._position(bbox, original.size),
                    label=label,
                    bbox_repaired=bbox_repaired,
                )
            )
        return observations

    def build_multimodal_observation(self, original: Image.Image, observations: list[CropObservation]) -> dict[str, Any]:
        """Return processor-facing data with original image first, crops after it."""

        if not observations:
            raise ValueError("observations cannot be empty")
        return {
            "multi_modal_data": {"image": [original.convert("RGB"), *(item.crop for item in observations)]},
            "image_metadata": [
                {"view": 0, "role": "global_reference"},
                *[
                    {"view": index, "role": "crop_evidence", **item.metadata()}
                    for index, item in enumerate(observations, start=1)
                ],
            ],
        }
