"""Batch multimodal preparation and crop observation caching."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterable

from PIL import Image


def image_key(image: Image.Image) -> str:
    image = image.convert("RGB")
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    return f"{image.width}x{image.height}:{digest}"


class ObservationCache:
    """Cache decoded original/crop observations before processor batching."""

    def __init__(self):
        self._values: dict[str, Image.Image] = {}

    def get_or_put(self, image: Image.Image) -> Image.Image:
        key = image_key(image)
        if key not in self._values:
            self._values[key] = image.convert("RGB").copy()
        return self._values[key]

    def __len__(self) -> int:
        return len(self._values)


@dataclass
class PreparedBatch:
    messages: list[list[dict[str, Any]]]
    processor_inputs: dict[str, Any]


class QwenVisionBatchProcessor:
    """Apply one resident Qwen processor to a batch of conversations.

    The processor is called once per batch.  Images remain ordered as
    original, crop-1, crop-2 for each conversation; the caller is responsible
    for retaining per-example image counts when mapping outputs back.
    """

    def __init__(self, processor: Any, cache: ObservationCache | None = None):
        self.processor = processor
        self.cache = cache or ObservationCache()

    def prepare(self, messages_batch: list[list[dict[str, Any]]]) -> PreparedBatch:
        texts = [self.processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]
        try:
            from qwen_vl_utils import process_vision_info
            image_inputs = []
            video_inputs = []
            for messages in messages_batch:
                one_images, one_videos = process_vision_info(messages)
                image_inputs.extend(one_images or [])
                video_inputs.extend(one_videos or [])
            kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
            if image_inputs:
                kwargs["images"] = image_inputs
            if video_inputs:
                kwargs["videos"] = video_inputs
        except ImportError:
            images = []
            for messages in messages_batch:
                for message in messages:
                    content = message.get("content", [])
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("type") == "image":
                                image = item.get("image")
                                if isinstance(image, Image.Image):
                                    images.append(self.cache.get_or_put(image))
            kwargs = {"text": texts, "images": images or None, "padding": True, "return_tensors": "pt"}
        return PreparedBatch(messages_batch, self.processor(**kwargs))
