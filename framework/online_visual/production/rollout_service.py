"""Async OpenAI-compatible rollout service for vLLM/SGLang deployments."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Any, Sequence

from PIL import Image


def _image_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _service_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert PIL image blocks to OpenAI-compatible image_url blocks."""

    converted = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            converted.append(dict(message))
            continue
        blocks = []
        for block in content:
            if block.get("type") == "image" and isinstance(block.get("image"), Image.Image):
                blocks.append({"type": "image_url", "image_url": {"url": _image_url(block["image"])}})
            else:
                blocks.append(block)
        converted.append({**message, "content": blocks})
    return converted


@dataclass(frozen=True)
class ServiceGeneration:
    text: str
    token_ids: list[int]
    request_id: str | None
    raw: Any = None


class AsyncOpenAIRolloutService:
    """Concurrent generation client for local vLLM or SGLang OpenAI APIs.

    Multiple requests are submitted concurrently.  vLLM/SGLang then perform
    continuous batching on the server.  The client does not pretend that an
    OpenAI response supplies training log-probabilities; the current actor
    still recomputes them locally during the SubTB update.
    """

    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY", timeout: float = 300.0, concurrency: int = 32):
        if concurrency < 1:
            raise ValueError("rollout concurrency must be positive")
        from openai import AsyncOpenAI

        self.model = model
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.semaphore = __import__("asyncio").Semaphore(concurrency)

    async def _one(self, messages: list[dict[str, Any]], request_id: str | None, **kwargs: Any) -> ServiceGeneration:
        async with self.semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=_service_messages(messages),
                **kwargs,
            )
        choice = response.choices[0]
        return ServiceGeneration(
            text=choice.message.content or "",
            token_ids=list(getattr(choice, "token_ids", []) or []),
            request_id=request_id,
            raw=response,
        )

    async def generate_many(self, requests: Sequence[tuple[str | None, list[dict[str, Any]], dict[str, Any]]]) -> list[ServiceGeneration]:
        return list(await __import__("asyncio").gather(*(
            self._one(messages, request_id, **kwargs)
            for request_id, messages, kwargs in requests
        )))

    async def sample_group(self, messages: list[dict[str, Any]], count: int, **kwargs: Any) -> list[ServiceGeneration]:
        """Sample K independent continuations for one condition in one call."""

        if count < 1:
            raise ValueError("sample count must be positive")
        async with self.semaphore:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=_service_messages(messages),
                n=count,
                **kwargs,
            )
        return [
            ServiceGeneration(
                text=choice.message.content or "",
                token_ids=list(getattr(choice, "token_ids", []) or []),
                request_id=None,
                raw=response,
            )
            for choice in response.choices
        ]

    async def close(self) -> None:
        await self.client.close()
