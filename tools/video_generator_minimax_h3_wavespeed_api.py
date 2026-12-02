"""MiniMax H3 text / first-frame / first+last-frame video on WaveSpeed.

API reference:
https://wavespeed.ai/docs/docs-api/wavespeed-ai/minimax-h3-image-to-video
https://wavespeed.ai/docs/docs-api/wavespeed-ai/minimax-h3-text-to-video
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


class VideoGeneratorMiniMaxH3WavespeedAPI(
    WaveSpeedResultMixin, VideoGeneratorKlingTurboWavespeedAPI
):
    video_prompt_profile = "minimax_h3"

    ASPECT_RATIOS = {"16:9", "9:16", "4:3", "3:4", "1:1", "21:9", "9:21"}
    RESOLUTIONS = {"480p", "540p", "768p", "1080p"}

    def __init__(
        self,
        api_key: str,
        duration: int = 5,
        resolution: str = "768p",
        aspect_ratio: str = "16:9",
        seed: Optional[int] = None,
        poll_interval_seconds: int = 8,
        timeout_seconds: int = 1800,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self._validate_duration(duration)
        resolution = self._normalize_resolution(resolution)
        if aspect_ratio not in self.ASPECT_RATIOS:
            raise ValueError(f"Unsupported MiniMax H3 aspect ratio: {aspect_ratio}")
        if seed is not None and type(seed) is not int:
            raise ValueError("MiniMax H3 seed must be an integer")
        super().__init__(
            api_key=api_key,
            t2v_model="wavespeed-ai/minimax-h3/text-to-video",
            ff2v_model="wavespeed-ai/minimax-h3/image-to-video",
            flf2v_model="wavespeed-ai/minimax-h3/image-to-video",
            duration=duration,
            aspect_ratio=aspect_ratio,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
            rate_limiter=rate_limiter,
        )
        self.resolution, self.seed = resolution, seed
        self.usage_records = []

    @property
    def supports_audio(self):
        return True

    # Inherited supports_native_voice_control=False: no Kling voice_ids protocol.
    # Inherited supports_risk_control_prompt_rewrite=True preserves existing retry hook.

    @staticmethod
    def _validate_duration(value):
        if type(value) is not int or not 3 <= value <= 15:
            raise ValueError(
                "MiniMax H3 duration must be an integer from 3 to 15 seconds"
            )

    @classmethod
    def _normalize_resolution(cls, value):
        if value == "720p":
            logging.info("MiniMax H3 maps pipeline 720p request to native 768p")
            value = "768p"
        if value not in cls.RESOLUTIONS:
            raise ValueError("MiniMax H3 resolution must be 480p, 540p, 768p or 1080p")
        return value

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
        if len(references) > 2:
            raise ValueError(
                "This MiniMax H3 adapter accepts only a first frame and optional last frame"
            )
        duration = self.duration if duration is None else duration
        resolution = self.resolution if resolution is None else resolution
        self._validate_duration(duration)
        resolution = self._normalize_resolution(resolution)
        selected_ratio = aspect_ratio or self.aspect_ratio
        if selected_ratio not in self.ASPECT_RATIOS:
            raise ValueError(f"Unsupported MiniMax H3 aspect ratio: {selected_ratio}")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("MiniMax H3 prompt must not be empty")
        seed = kwargs.get("seed", self.seed)
        if seed is not None and type(seed) is not int:
            raise ValueError("MiniMax H3 seed must be an integer")
        for unsupported in (
            "generate_audio",
            "enable_web_search",
            "voice_ids",
            "negative_prompt",
            "guidance_scale",
            "cfg_scale",
        ):
            if unsupported in kwargs:
                raise ValueError(
                    f"MiniMax H3 does not expose {unsupported} in this API"
                )
        model = self.ff2v_model if references else self.t2v_model
        payload = {
            "prompt": prompt,
            "duration": duration,
            "resolution": resolution,
        }
        # I2V inherits its canvas from the first frame; aspect_ratio is T2V-only.
        if not references:
            payload["aspect_ratio"] = selected_ratio
        if seed is not None:
            payload["seed"] = seed
        rewrite = kwargs.get("risk_control_prompt_rewriter")
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=max(self.timeout_seconds + 60, 3600))
        ) as session:
            # Upload once; retain the identical first/last frames across safety retries.
            if references:
                payload["image"] = await self._upload_asset(
                    session, references[0], "image"
                )
            if len(references) == 2:
                payload["last_image"] = await self._upload_asset(
                    session, references[1], "last_image"
                )
            for attempt in range(2):
                request_id = uuid.uuid4().hex[:12]
                try:
                    submitted = await self._submit_prediction(
                        session, model, payload, request_id
                    )
                    completed = await self._complete_prediction(session, submitted)
                    url = self._pick_output_url(completed)
                    usage = {
                        "prediction_id": submitted["id"],
                        "request_id": request_id,
                        "model": model,
                        "duration": duration,
                        "resolution": resolution,
                        "native_audio": True,
                        "reference_image_count": len(references),
                        "seed": seed,
                    }
                    self.usage_records.append(usage)
                    logging.info(
                        "WAVESPEED_MINIMAX_H3_USAGE %s",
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
        raise AssertionError("MiniMax H3 retry loop exited unexpectedly")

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
