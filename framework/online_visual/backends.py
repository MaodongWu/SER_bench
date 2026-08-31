"""HF, vLLM and SGLang backend adapters for multimodal online rollouts.

DeepEyes already established the important transport convention: an image
observation is returned as multimodal data and the processor is run again for
the next turn. These adapters expose that convention without importing
DeepEyes' global tool registry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import copy
import base64
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol, Sequence

from PIL import Image


@dataclass
class BackendOutput:
    text: str
    token_ids: list[int] = field(default_factory=list)
    token_log_probs: list[float] | None = None
    context: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


class GenerationBackend(Protocol):
    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> BackendOutput:
        """Generate one policy segment from a complete multimodal message history."""


@dataclass
class BatchGenerationRequest:
    """One independent SER request submitted to a continuous-batching engine.

    ``messages`` remains the canonical SER wire representation.  The request
    id is kept outside the prompt so engine reordering cannot change trajectory
    ownership when variable-length multimodal requests finish out of order.
    """

    request_id: str
    messages: list[dict[str, Any]]
    generation_kwargs: dict[str, Any] = field(default_factory=dict)


class BatchGenerationBackend(Protocol):
    def generate_batch(self, requests: Sequence[BatchGenerationRequest]) -> list[BackendOutput]:
        """Generate independent requests with one continuous-batching call."""


def _collect_pil_images(messages: list[dict[str, Any]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for message in messages:
        content = message.get("content", [])
        if isinstance(content, str):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image":
                image = item.get("image")
                if isinstance(image, Image.Image):
                    images.append(image.convert("RGB"))
    return images


class HFQwenVLBackend:
    """Real HuggingFace backend for Qwen2.5-VL-style processors."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        model: Any = None,
        processor: Any = None,
        max_pixels: int | None = None,
        min_pixels: int | None = None,
        adapter_path: str | None = None,
    ):
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        if processor is None:
            processor_kwargs: dict[str, Any] = {"trust_remote_code": True, "use_fast": False}
            if max_pixels is not None:
                processor_kwargs["max_pixels"] = max_pixels
            if min_pixels is not None:
                processor_kwargs["min_pixels"] = min_pixels
            processor = AutoProcessor.from_pretrained(model_path, **processor_kwargs)
        self.processor = processor
        if model is None:
            try:
                from transformers import Qwen2_5_VLForConditionalGeneration

                model_cls = Qwen2_5_VLForConditionalGeneration
            except ImportError:
                from transformers import AutoModelForVision2Seq

                model_cls = AutoModelForVision2Seq
            torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            model = model_cls.from_pretrained(model_path, torch_dtype=torch_dtype, trust_remote_code=True)
        self.model = model.to(device)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path, is_trainable=True)
        self.actor_model = self.model
        self.model.eval()
        self.device = device
        self.model_path = model_path

    def configure_training(self, tuning: str = "full", lora_rank: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05) -> None:
        """Prepare the actor used by rollout and current-policy recomputation.

        A smoke test must exercise actor gradients without allocating full-model
        Adam states on one 80GB card.  LoRA therefore freezes the Qwen base while
        keeping the actual VLM as P_theta; ``full`` remains available for later
        sharded formal training.
        """
        if tuning not in {"full", "lora", "frozen"}:
            raise ValueError("tuning must be 'full', 'lora', or 'frozen'")
        self.model.config.use_cache = False
        if tuning in {"full", "lora"}:
            if hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()
        if tuning == "lora":
            if hasattr(self.model, "peft_config"):
                # A supervised warm-start adapter is already the trainable
                # policy; do not stack a second adapter on top of it.
                self.actor_model = self.model
            else:
                from peft import LoraConfig, get_peft_model

                self.actor_model = get_peft_model(
                    self.model,
                    LoraConfig(
                        r=lora_rank,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                        bias="none",
                        task_type="CAUSAL_LM",
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    ),
                )
        elif tuning == "frozen":
            for parameter in self.model.parameters():
                parameter.requires_grad_(False)
            self.actor_model = self.model
        else:
            for parameter in self.model.parameters():
                parameter.requires_grad_(True)
            self.actor_model = self.model
        self.actor_tuning = tuning

    def _prepare(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = _collect_pil_images(messages)
        try:
            from qwen_vl_utils import process_vision_info

            image_inputs, video_inputs = process_vision_info(messages)
            kwargs: dict[str, Any] = {"text": [text], "padding": True, "return_tensors": "pt"}
            if image_inputs:
                kwargs["images"] = image_inputs
            if video_inputs:
                kwargs["videos"] = video_inputs
        except ImportError:
            kwargs = {"text": [text], "images": images or None, "padding": True, "return_tensors": "pt"}
        inputs = self.processor(**kwargs)
        return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}

    @property
    def _generation_model(self) -> Any:
        """Return the underlying HF model for generation-only calls.

        DDP wraps ``forward`` but does not expose HuggingFace's ``generate``
        method. Generation is under ``no_grad`` and does not need DDP hooks;
        recomputation below still calls the DDP wrapper so gradients synchronize.
        """

        return self.actor_model.module if hasattr(self.actor_model, "module") else self.actor_model

    @staticmethod
    def _decode(processor: Any, token_ids: Any) -> str:
        return processor.batch_decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int = 256, temperature: float = 0.7, do_sample: bool = True, **kwargs: Any) -> BackendOutput:
        inputs = self._prepare(messages)
        input_length = int(inputs["input_ids"].shape[1])
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature if do_sample else 1.0,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        generation_kwargs.update(kwargs)
        with self.torch.no_grad():
            generated = self._generation_model.generate(**inputs, **generation_kwargs)
        sequences = generated.sequences[:, input_length:]
        token_ids = sequences[0].detach().cpu().tolist()
        text = self._decode(self.processor, sequences)
        token_log_probs = None
        if generated.scores:
            values = []
            for score, token_id in zip(generated.scores, token_ids):
                values.append(float(self.torch.log_softmax(score[0], dim=-1)[token_id].detach().cpu()))
            token_log_probs = values
        return BackendOutput(text=text, token_ids=token_ids, token_log_probs=token_log_probs, context={"messages": messages, "inputs": inputs, "input_length": input_length})

    def recompute(self, messages: list[dict[str, Any]], token_ids: list[int]) -> dict[str, Any]:
        """Recompute one sampled response under its exact generation context.

        ``response_hidden_states[t]`` is the hidden state after consuming
        generated token ``t``.  Exposing every response boundary lets the
        tensorizer split a continuously sampled response into semantic edges
        without inserting synthetic chat turns and changing the policy
        conditioning context.
        """

        import torch

        inputs = self._prepare(messages)
        prompt_length = int(inputs["input_ids"].shape[1])
        response = torch.tensor([token_ids], dtype=inputs["input_ids"].dtype, device=self.device)
        input_ids = torch.cat([inputs["input_ids"], response], dim=1)
        attention_mask = torch.cat([inputs["attention_mask"], torch.ones_like(response)], dim=1)
        forward_inputs = dict(inputs)
        forward_inputs["input_ids"] = input_ids
        forward_inputs["attention_mask"] = attention_mask
        forward_inputs["output_hidden_states"] = True
        forward_inputs["return_dict"] = True
        forward_inputs["use_cache"] = False
        with torch.set_grad_enabled(self.actor_model.training):
            output = self.actor_model(**forward_inputs)
        logits = output.logits[:, prompt_length - 1 : prompt_length - 1 + len(token_ids), :]
        target = response
        log_probs = torch.log_softmax(logits, dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)[0]
        hidden_states = output.hidden_states[-1][0]
        hidden = hidden_states[prompt_length - 1]
        end_hidden = hidden_states[prompt_length + len(token_ids) - 1] if token_ids else hidden
        response_hidden_states = hidden_states[prompt_length : prompt_length + len(token_ids)]
        return {
            "token_log_probs": log_probs,
            "boundary_hidden": hidden,
            "end_hidden": end_hidden,
            "response_hidden_states": response_hidden_states,
            "output": output,
        }

    def recompute_batch(
        self, requests: Sequence[tuple[list[dict[str, Any]], list[int]]]
    ) -> list[dict[str, Any]]:
        """Batch-recompute hook for the production tensorizer.

        The exact-context multimodal forward currently remains single-flight:
        requests can have different image counts and prompt lengths, and
        Qwen's visual placeholders must stay aligned per request.  Keeping the
        hook here gives the trainer one stable API; a packed implementation can
        replace this method later without changing trajectory code.
        """
        return [self.recompute(messages, token_ids) for messages, token_ids in requests]

    def split_response_at(self, token_ids: list[int], marker: str) -> int | None:
        """Return the first token index whose decoded prefix contains marker."""

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        for index in range(1, len(token_ids) + 1):
            decoded = tokenizer.decode(token_ids[:index], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if marker in decoded:
                return index
        return None

    def split_response_text(self, token_ids: list[int], text: str, marker: str) -> int | None:
        """Locate a text marker by encoding its complete prefix once.

        Prefix-by-prefix decode is not reliable for Qwen special/byte tokens.
        """
        position = text.find(marker)
        if position < 0:
            return None
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        prefix_ids = tokenizer.encode(text[: position + len(marker)], add_special_tokens=False)
        if list(token_ids[: len(prefix_ids)]) == list(prefix_ids):
            return len(prefix_ids)
        return None


class VLLMBackend:
    """Adapter for an already-created vLLM engine; no vLLM import at module load."""

    def __init__(self, engine: Any, processor: Any, sampling_params: Any):
        self.engine = engine
        self.processor = processor
        self.sampling_params = sampling_params

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> BackendOutput:
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images = _collect_pil_images(messages)
        request = {"prompt": prompt, "multi_modal_data": {"image": images}}
        outputs = self.engine.generate([request], self.sampling_params, use_tqdm=False)
        result = outputs[0].outputs[0]
        return BackendOutput(text=result.text, token_ids=list(result.token_ids), token_log_probs=None, context={"messages": messages, "request": request})

    def generate_batch(self, requests: Sequence[BatchGenerationRequest]) -> list[BackendOutput]:
        """Submit a heterogeneous multimodal batch to vLLM.

        vLLM performs continuous batching internally; SER keeps request order
        explicit because completion order is not guaranteed for variable-length
        action/crop responses.
        """

        if not requests:
            return []
        engine_requests = []
        for item in requests:
            prompt = self.processor.apply_chat_template(
                item.messages, tokenize=False, add_generation_prompt=True
            )
            images = _collect_pil_images(item.messages)
            payload: dict[str, Any] = {
                "prompt": prompt,
                "multi_modal_data": {"image": images},
            }
            engine_requests.append(payload)
        sampling_params = self.sampling_params
        # Each SER batch is a single semantic stage (action or stage-2), so
        # one sampling configuration is valid for the whole batch.  Honor the
        # stage budget without mutating the shared engine default.
        requested_kwargs = requests[0].generation_kwargs
        if requested_kwargs:
            sampling_params = copy.copy(self.sampling_params)
            for key, value in requested_kwargs.items():
                if hasattr(sampling_params, key):
                    setattr(sampling_params, key, value)
        outputs = self.engine.generate(
            engine_requests,
            sampling_params,
            use_tqdm=False,
        )
        if len(outputs) != len(requests):
            raise RuntimeError(
                f"vLLM returned {len(outputs)} outputs for {len(requests)} requests"
            )
        return [
            BackendOutput(
                text=result.outputs[0].text,
                token_ids=list(result.outputs[0].token_ids),
                token_log_probs=None,
                context={"messages": request.messages, "request": engine_request},
                metadata={"request_id": request.request_id},
            )
            for request, engine_request, result in zip(requests, engine_requests, outputs)
        ]


class SGLangBackend:
    """Small duck-typed adapter for SGLang/OpenAI-compatible local clients."""

    def __init__(self, client: Any, processor: Any = None):
        self.client = client
        self.processor = processor

    def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> BackendOutput:
        if hasattr(self.client, "generate"):
            result = self.client.generate(messages=messages, **kwargs)
        elif hasattr(self.client, "chat"):
            result = self.client.chat(messages=messages, **kwargs)
        else:
            raise TypeError("SGLang client must provide generate or chat")
        if isinstance(result, str):
            return BackendOutput(text=result, context={"messages": messages})
        text = result.get("text", result.get("output", "")) if isinstance(result, dict) else str(result)
        token_ids = result.get("token_ids", []) if isinstance(result, dict) else []
        return BackendOutput(text=text, token_ids=list(token_ids), context={"messages": messages, "raw": result})


class OpenAICompatibleBackend:
    """SER generation backend backed by a vLLM OpenAI-compatible server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        timeout: float = 180.0,
        max_retries: int = 5,
        retry_backoff_s: float = 1.0,
        image_format: str | None = None,
        image_jpeg_quality: int | None = None,
        extra_body: dict[str, Any] | None = None,
        tokenizer: Any | None = None,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        selected_format = image_format or os.getenv("LMMS_IMAGE_ENCODE_FORMAT", "PNG")
        self.image_format = selected_format.upper()
        if self.image_format == "JPG":
            self.image_format = "JPEG"
        if self.image_format not in {"PNG", "JPEG", "WEBP"}:
            raise ValueError("image_format must be PNG, JPEG/JPG, or WEBP")
        quality_env = os.getenv("LMMS_IMAGE_JPEG_QUALITY", "85")
        self.image_jpeg_quality = int(image_jpeg_quality if image_jpeg_quality is not None else quality_env)
        if not 1 <= self.image_jpeg_quality <= 100:
            raise ValueError("image_jpeg_quality must be between 1 and 100")
        self.extra_body = dict(extra_body or {})
        self.tokenizer = tokenizer

    def _data_url(self, image: Image.Image) -> str:
        buffer = io.BytesIO()
        save_kwargs: dict[str, Any] = {}
        if self.image_format in {"JPEG", "WEBP"}:
            image = image.convert("RGB")
            save_kwargs["quality"] = self.image_jpeg_quality
        image.save(buffer, format=self.image_format, **save_kwargs)
        mime = "image/jpeg" if self.image_format == "JPEG" else f"image/{self.image_format.lower()}"
        return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def _messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                converted.append({"role": message["role"], "content": content})
                continue
            parts = []
            for item in content:
                if item.get("type") == "text":
                    parts.append({"type": "text", "text": item.get("text", "")})
                elif item.get("type") == "image":
                    parts.append({"type": "image_url", "image_url": {"url": self._data_url(item["image"])}})
            converted.append({"role": message["role"], "content": parts})
        return converted

    def split_response_text(self, token_ids: list[int], text: str, marker: str) -> int | None:
        if self.tokenizer is None:
            return None
        position = text.find(marker)
        if position < 0:
            return None
        prefix_ids = self.tokenizer.encode(text[: position + len(marker)], add_special_tokens=False)
        return len(prefix_ids) if list(token_ids[: len(prefix_ids)]) == list(prefix_ids) else None

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int = 256, temperature: float = 0.7, do_sample: bool = True, **kwargs: Any) -> BackendOutput:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(messages),
            "max_tokens": max_new_tokens,
            "temperature": temperature if do_sample else 0.0,
        }
        for key in ("top_p", "seed", "presence_penalty", "frequency_penalty", "n", "stop", "response_format"):
            value = kwargs.get(key)
            if value is not None:
                params[key] = value
        request_extra_body = kwargs.get("extra_body")
        if request_extra_body is not None:
            if not isinstance(request_extra_body, dict):
                raise TypeError("extra_body must be a dict when provided")
            merged_extra_body = dict(self.extra_body)
            merged_extra_body.update(request_extra_body)
            params["extra_body"] = merged_extra_body
        elif self.extra_body:
            params["extra_body"] = dict(self.extra_body)

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(**params)
                content = response.choices[0].message.content
                if isinstance(content, list):
                    text = "".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                else:
                    text = content or ""
                # OpenAI-compatible APIs do not reliably return generated
                # token ids.  When a local tokenizer is supplied (the
                # standalone batch trainer does this), reconstruct ids from
                # the returned text so trajectory spans and HF recomputation
                # remain usable.  This is intentionally opt-in and leaves the
                # existing evaluation backend behavior unchanged.
                token_ids: list[int] = []
                if self.tokenizer is not None:
                    token_ids = list(self.tokenizer.encode(text, add_special_tokens=False))
                return BackendOutput(text=text, token_ids=token_ids, context={"messages": messages, "raw": response, "request": params})
            except Exception as exc:
                last_error = exc
                if attempt + 1 >= self.max_retries:
                    break
                if self.retry_backoff_s:
                    time.sleep(self.retry_backoff_s)
        assert last_error is not None
        raise last_error

    def generate_batch(self, requests: Sequence[BatchGenerationRequest], max_workers: int | None = None) -> list[BackendOutput]:
        """Submit one semantic rollout stage concurrently.

        The OpenAI-compatible server (vLLM/SGLang) performs continuous
        batching across these requests; the client-side pool prevents the
        old one-request-at-a-time bottleneck while preserving input order.
        """
        if not requests:
            return []
        workers = max_workers or int(os.getenv("SER_VLLM_BATCH_WORKERS", "8"))
        workers = max(1, min(workers, len(requests)))
        def one(request: BatchGenerationRequest) -> BackendOutput:
            return self.generate(request.messages, **request.generation_kwargs)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, requests))
