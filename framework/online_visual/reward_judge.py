"""Online external answer/evidence reward judge.

The API call is intentionally made at terminal time. It is not used to rank
pre-existing routes and it is not a hidden selector.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import hashlib
import threading
from pathlib import Path
from typing import Any

from PIL import Image

from .reward_adapter import RewardComponents, merge_reward_components


def _image_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


class ExternalVisionRewardJudge:
    """Produce terminal reward components; never estimate state flow.

    `R` is the terminal feedback signal. `F_phi` is the separate trainable
    state-flow estimator in `flow_head.py`.
    """

    def __init__(self, model: str, base_url: str | None = None, api_key_env: str = "SILICONFLOW_API_KEY", timeout: float = 120.0, max_retries: int = 4):
        self.model = model
        self.base_url = base_url or os.getenv("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1")
        self.api_key = os.getenv(api_key_env)
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        if not self.api_key:
            raise RuntimeError(f"missing API key environment variable: {api_key_env}")
        from openai import OpenAI

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=timeout)

    def score(self, question: str, reference: str, answer: str, evidence: str, images: list[Image.Image] | None = None, choices: list[dict[str, Any]] | None = None) -> RewardComponents:
        choice_text = ""
        if choices:
            choice_text = "\nChoices:\n" + "\n".join(
                f"({c.get('letter', '?')}) {c.get('text', '')}" if isinstance(c, dict) else str(c)
                for c in choices
            )
        content: list[dict[str, Any]] = [{"type": "text", "text": (
            "Judge this visual answer. Return exactly JSON with numeric fields "
            "answer_score, evidence_score, format_score, each in [0,1]. "
            "If choices are provided and the reference is a letter, first resolve "
            "that letter to its option text. Judge answer_score by semantic "
            "equivalence to that resolved answer, not literal string equality; "
            "a response may state the option text or a numeric/word equivalent. "
            "Do not require the model to output the reference letter. Keep "
            "format_score separate and award it only for protocol formatting.\n"
            f"Question: {question}{choice_text}\nReference answer: {reference}\n"
            f"Model answer: {answer}\nGrounded evidence: {evidence}"
        )}]
        for image in images or []:
            content.append({"type": "image_url", "image_url": {"url": _image_data_url(image)}})
        last_error: Exception | None = None
        value: dict[str, Any] = {}
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "system", "content": "You are a strict multimodal reward judge. Return JSON only; do not think aloud."}, {"role": "user", "content": content}],
                    temperature=0.0,
                    max_tokens=128,
                    response_format={"type": "json_object"},
                    extra_body={"enable_thinking": False},
                )
                message = response.choices[0].message
                raw = message.content or ""
                # Some reasoning-capable endpoints leave content empty if
                # thinking was enabled server-side. Keep this fallback for
                # compatibility, but reject empty output as a retryable error.
                if not raw:
                    raw = str(getattr(message, "reasoning_content", "") or "")
                if not raw.strip():
                    raise ValueError("judge returned empty content")
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError:
                    left, right = raw.find("{"), raw.rfind("}")
                    value = json.loads(raw[left : right + 1]) if left >= 0 and right > left else {}
                if all(key in value for key in ("answer_score", "evidence_score")):
                    break
                raise ValueError(f"judge JSON missing required scores: {raw[:500]!r}")
            except Exception as exc:
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                if status_code in {401, 403}:
                    raise RuntimeError(
                        f"external reward judge authentication failed (HTTP {status_code}); "
                        f"check {self.model} API key and base URL"
                    ) from exc
                if attempt + 1 == self.max_retries:
                    raise RuntimeError(f"external reward judge failed after {self.max_retries} attempts: {exc}") from exc
                time.sleep(min(2 ** attempt, 8))
        if last_error is not None and not value:
            raise RuntimeError(f"external reward judge returned no usable score: {last_error}")
        return RewardComponents(
            answer=float(value["answer_score"]),
            evidence=float(value["evidence_score"]),
            format=float(value.get("format_score", 0.0)),
        )


class CachedRewardJudge:
    """Thread-safe persistent cache around one or more reward providers."""

    def __init__(self, provider: Any, path: str | Path):
        self.provider = provider
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, RewardComponents] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    self._cache[str(row["key"])] = RewardComponents(**row["components"])
                except Exception:
                    continue

    @staticmethod
    def _key(question: str, reference: str, answer: str, evidence: str, choices: Any, images: Any = None) -> str:
        image_fingerprints = []
        for image in images or []:
            try:
                image_fingerprints.append(hashlib.sha256(image.convert("RGB").tobytes()).hexdigest())
            except Exception:
                image_fingerprints.append(repr(image))
        payload = json.dumps([question, reference, answer, evidence, choices, image_fingerprints], ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def score(self, **kwargs: Any) -> RewardComponents:
        key = self._key(kwargs.get("question", ""), kwargs.get("reference", ""), kwargs.get("answer", ""), kwargs.get("evidence", ""), kwargs.get("choices", []), kwargs.get("images", []))
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached
        value = self.provider.score(**kwargs)
        if not isinstance(value, RewardComponents):
            raise TypeError("reward provider must return RewardComponents")
        with self._lock:
            if key not in self._cache:
                self._cache[key] = value
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"key": key, "components": value.__dict__}, ensure_ascii=False) + "\n")
        return value


class CompositeRewardJudge:
    """Combine multiple independent reward providers with explicit weights."""

    def __init__(self, providers: list[Any], weights: list[float] | None = None):
        if not providers:
            raise ValueError("at least one reward provider is required")
        self.providers = providers
        self.weights = weights

    def score(self, **kwargs: Any) -> RewardComponents:
        return merge_reward_components(
            [provider.score(**kwargs) for provider in self.providers], self.weights
        )
