"""Generation and token accounting for a single policy completion."""


from __future__ import annotations
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence
import torch
from qwen_vl_utils import process_vision_info
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoProcessor
from training.shared.segments import PolicySegment
from utils.role_names import response_token_limit


def _normalize_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for message in messages:
        item = copy.deepcopy(dict(message))
        content = item.get("content")
        if isinstance(content, list):
            normalized = []
            for part in content:
                if not isinstance(part, Mapping):
                    normalized.append(part)
                    continue
                part = dict(part)
                if part.get("type") == "image_url":
                    value = part.get("image_url")
                    value = value.get("url") if isinstance(value, Mapping) else value
                    value = str(value or "").removeprefix("file://")
                    part = {"type": "image", "image": value}
                elif part.get("type") == "image" and "image" not in part:
                    part = {"type": "image", "image": str(part.get("path") or "")}
                normalized.append(part)
            item["content"] = normalized
        output.append(item)
    return output


def _image_paths(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    paths = []
    for message in messages:
        for part in message.get("content") if isinstance(message.get("content"), list) else []:
            if isinstance(part, Mapping) and part.get("type") == "image":
                value = str(part.get("image") or "").removeprefix("file://")
                if value:
                    paths.append(value)
    return paths


class TransformersSegmentActor:
    def __init__(
        self,
        *,
        model: DistributedDataParallel,
        processor: AutoProcessor,
        device: torch.device,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ):
        self.model = model
        self.processor = processor
        self.device = device
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.segments: list[PolicySegment] = []
        self.stage = "verifier"
        self._lock = asyncio.Lock()

    @property
    def module(self):
        return self.model.module

    def set_stage(self, stage: str) -> None:
        self.stage = stage

    def _inputs(self, messages: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, torch.Tensor]]:
        messages = _normalize_messages(messages)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs or None,
            videos=video_inputs or None,
            padding=True,
            return_tensors="pt",
        )
        return messages, {key: value.to(self.device) for key, value in inputs.items()}

    def _generate_sync(
        self,
        messages: Sequence[Mapping[str, Any]],
        stage: str,
        max_new_tokens: int,
    ) -> str:
        normalized, inputs = self._inputs(messages)
        prompt_length = int(inputs["input_ids"].shape[1])
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": self.do_sample,
            "use_cache": True,
        }
        if self.do_sample:
            kwargs.update(temperature=self.temperature, top_p=self.top_p)
        was_training = self.module.training
        # Generation with gradient checkpointing enabled while the module is
        # in train mode disables/perturbs KV-cache handling in Qwen-VL and can
        # terminate after only ``{\n``.  Rollouts are inference: temporarily
        # use eval mode, then restore train mode before log-prob backprop.
        self.module.eval()
        try:
            with torch.inference_mode():
                generated = self.module.generate(**inputs, **kwargs)
        finally:
            if was_training:
                self.module.train()
        response_ids = generated[0, prompt_length:].tolist()
        text = self.processor.tokenizer.decode(response_ids, skip_special_tokens=True)
        self.segments.append(PolicySegment(
            stage=stage,
            messages=normalized,
            response_text=text,
            response_ids=response_ids,
            prompt_token_count=prompt_length,
            image_paths=_image_paths(normalized),
        ))
        return text

    async def generate(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        stage: str,
        max_new_tokens: int,
    ) -> str:
        async with self._lock:
            return self._generate_sync(messages, stage, max_new_tokens)

    async def ainvoke(self, messages: Sequence[Mapping[str, Any]]) -> SimpleNamespace:
        limit = response_token_limit(self.stage, 2048)
        content = await self.generate(
            messages,
            stage=self.stage,
            max_new_tokens=limit,
        )
        return SimpleNamespace(content=content)


def _write_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
