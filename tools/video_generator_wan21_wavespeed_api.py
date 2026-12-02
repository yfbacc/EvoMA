"""Wan 2.1 480p first-frame image-to-video on WaveSpeed.

API reference:
https://wavespeed.ai/docs/docs-api/wavespeed-ai/wan-2.1-i2v-480p
"""

import asyncio
import json
import logging
import uuid
from typing import Optional

import aiohttp

from interfaces.video_output import VideoOutput
from utils.rate_limiter import RateLimiter
from .video_generator_kling_turbo_wavespeed_api import (
    VideoGeneratorKlingTurboWavespeedAPI,
    WaveSpeedKlingSubmitError,
    WaveSpeedRiskControlError,
)
from .wavespeed_result import WaveSpeedResultMixin


class VideoGeneratorWan21WavespeedAPI(
    WaveSpeedResultMixin, VideoGeneratorKlingTurboWavespeedAPI
):
    """Generate 480p clips from exactly one starting image with Wan 2.1."""

    MODEL = "wavespeed-ai/wan-2.1/i2v-480p"
    SIZES = {"832*480", "480*832"}
    ASPECT_RATIO_TO_SIZE = {"16:9": "832*480", "9:16": "480*832"}

    def __init__(
        self,
        api_key: str,
        duration: int = 5,
        resolution: str = "480p",
        aspect_ratio: str = "16:9",
        negative_prompt: str = (
            "blurry, jittery, shaky camera, low quality, distorted face, "
            "warped hands, inconsistent motion"
        ),
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        flow_shift: float = 3.0,
        seed: int = -1,
        poll_interval_seconds: int = 8,
        timeout_seconds: int = 1800,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self._validate_duration(duration)
        self._validate_resolution(resolution)
        self._size_for(resolution, aspect_ratio)
        self._validate_generation_options(
            num_inference_steps, guidance_scale, flow_shift, seed
        )
        super().__init__(
            api_key=api_key,
            t2v_model=self.MODEL,
            ff2v_model=self.MODEL,
            flf2v_model=self.MODEL,
            duration=duration,
            aspect_ratio=aspect_ratio,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
            rate_limiter=rate_limiter,
        )
        self.resolution = resolution
        self.num_inference_steps = num_inference_steps
        self.flow_shift = flow_shift
        self.seed = seed
        self.usage_records = []

    @property
    def supports_audio(self) -> bool:
        return False

    @staticmethod
    def _validate_duration(value) -> None:
        if type(value) is not int or not 5 <= value <= 10:
            raise ValueError("Wan 2.1 duration must be an integer from 5 to 10 seconds")

    @classmethod
    def _validate_resolution(cls, value) -> None:
        if value != "480p" and value not in cls.SIZES:
            raise ValueError(
                "Wan 2.1 resolution must be 480p, 832*480, or 480*832"
            )

    @classmethod
    def _size_for(cls, resolution: str, aspect_ratio: str) -> str:
        if resolution in cls.SIZES:
            return resolution
        try:
            return cls.ASPECT_RATIO_TO_SIZE[aspect_ratio]
        except KeyError as exc:
            raise ValueError("Wan 2.1 aspect ratio must be 16:9 or 9:16") from exc

    @staticmethod
    def _validate_generation_options(
        num_inference_steps, guidance_scale, flow_shift, seed
    ) -> None:
        if type(num_inference_steps) is not int or not 1 <= num_inference_steps <= 40:
            raise ValueError("Wan 2.1 num_inference_steps must be an integer from 1 to 40")
        if type(guidance_scale) not in (int, float) or not 0 <= guidance_scale <= 20:
            raise ValueError("Wan 2.1 guidance_scale must be between 0 and 20")
        if type(flow_shift) not in (int, float) or not 1 <= flow_shift <= 10:
            raise ValueError("Wan 2.1 flow_shift must be between 1 and 10")
        if type(seed) is not int:
            raise ValueError("Wan 2.1 seed must be an integer")

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths=None,
        resolution: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        duration: Optional[int] = None,
        **kwargs,
    ) -> VideoOutput:
        references = list(reference_image_paths or [])
        if len(references) != 1:
            raise ValueError("Wan 2.1 I2V requires exactly one first-frame image")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Wan 2.1 prompt must not be empty")

        duration = self.duration if duration is None else duration
        resolution = self.resolution if resolution is None else resolution
        selected_ratio = aspect_ratio or self.aspect_ratio
        self._validate_duration(duration)
        self._validate_resolution(resolution)
        size = self._size_for(resolution, selected_ratio)

        negative_prompt = kwargs.get("negative_prompt", self.negative_prompt)
        num_inference_steps = kwargs.get(
            "num_inference_steps", self.num_inference_steps
        )
        guidance_scale = kwargs.get("guidance_scale", self.guidance_scale)
        flow_shift = kwargs.get("flow_shift", self.flow_shift)
        seed = kwargs.get("seed", self.seed)
        self._validate_generation_options(
            num_inference_steps, guidance_scale, flow_shift, seed
        )
        if not isinstance(negative_prompt, str):
            raise ValueError("Wan 2.1 negative_prompt must be a string")
        for unsupported in ("generate_audio", "enable_web_search", "voice_ids"):
            if unsupported in kwargs:
                raise ValueError(f"Wan 2.1 does not expose {unsupported} in this API")

        payload = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "size": size,
            "num_inference_steps": num_inference_steps,
            "duration": duration,
            "guidance_scale": guidance_scale,
            "flow_shift": flow_shift,
            "seed": seed,
        }
        rewrite = kwargs.get("risk_control_prompt_rewriter")
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=max(self.timeout_seconds + 60, 3600))
        ) as session:
            payload["image"] = await self._upload_asset(
                session, references[0], "image"
            )
            for attempt in range(2):
                request_id = uuid.uuid4().hex[:12]
                try:
                    submitted = await self._submit_prediction(
                        session, self.MODEL, payload, request_id
                    )
                    completed = await self._complete_prediction(session, submitted)
                    url = self._pick_output_url(completed)
                    usage = {
                        "prediction_id": submitted["id"],
                        "request_id": request_id,
                        "model": self.MODEL,
                        "duration": duration,
                        "size": size,
                        "native_audio": False,
                        "reference_image_count": 1,
                        "num_inference_steps": num_inference_steps,
                        "guidance_scale": guidance_scale,
                        "flow_shift": flow_shift,
                        "seed": seed,
                    }
                    self.usage_records.append(usage)
                    logging.info(
                        "WAVESPEED_WAN21_I2V_USAGE %s",
                        json.dumps(usage, sort_keys=True),
                    )
                    return VideoOutput(fmt="url", ext="mp4", data=url)
                except (WaveSpeedRiskControlError, WaveSpeedKlingSubmitError) as exc:
                    is_risk = (
                        isinstance(exc, WaveSpeedRiskControlError)
                        or str(exc.provider_code) == "1200"
                    )
                    if not is_risk or attempt or not callable(rewrite):
                        raise
                    revised = rewrite(payload["prompt"], str(exc))
                    if asyncio.iscoroutine(revised):
                        revised = await revised
                    revised = str(revised or "").strip()
                    if not revised or revised == payload["prompt"]:
                        raise
                    payload["prompt"] = revised
        raise AssertionError("Wan 2.1 retry loop exited unexpectedly")

    async def generate_videos(
        self,
        prompts,
        reference_image_paths_list,
        resolution=None,
        duration=None,
        **kwargs,
    ):
        if len(prompts) != len(reference_image_paths_list):
            raise ValueError(
                "prompts and reference_image_paths_list must have equal length"
            )
        return [
            await self.generate_single_video(
                prompt, refs, resolution=resolution, duration=duration, **kwargs
            )
            for prompt, refs in zip(prompts, reference_image_paths_list)
        ]
