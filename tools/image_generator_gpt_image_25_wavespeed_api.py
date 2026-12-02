"""GPT Image 2.5 Flare/Sunburst on WaveSpeed, with legacy upload/submit transport.

API reference:
https://wavespeed.ai/docs/docs-api/openai/openai-gpt-image-2.5-flare-edit
https://wavespeed.ai/models/openai/gpt-image-2.5-flare/text-to-image
"""

import json
import logging
import uuid
from typing import Optional

import aiohttp

from interfaces.image_output import ImageOutput
from utils.rate_limiter import RateLimiter
from .image_generator_gpt_image_2_wavespeed_api import (
    ImageGeneratorGptImage2WavespeedAPI,
)
from .wavespeed_result import WaveSpeedResultMixin


class ImageGeneratorGptImage25WavespeedAPI(
    WaveSpeedResultMixin, ImageGeneratorGptImage2WavespeedAPI
):
    supports_candidate_edit = True
    max_reference_images = 16

    ASPECT_RATIOS = {
        "1:1",
        "3:2",
        "2:3",
        "3:4",
        "4:3",
        "4:5",
        "5:4",
        "9:16",
        "16:9",
        "21:9",
        "2:1",
        "1:2",
        "3:1",
        "1:3",
        "9:21",
    }

    def __init__(
        self,
        api_key: str,
        variant: str = "flare",
        resolution: str = "1k",
        quality: str = "medium",
        output_format: str = "png",
        poll_interval_seconds: int = 2,
        timeout_seconds: int = 900,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        if variant not in {"flare", "sunburst"}:
            raise ValueError("GPT Image 2.5 variant must be flare or sunburst")
        self.variant = variant
        super().__init__(
            api_key=api_key,
            text_to_image_model=f"openai/gpt-image-2.5-{variant}/text-to-image",
            edit_model=f"openai/gpt-image-2.5-{variant}/edit",
            resolution=resolution,
            quality=quality,
            output_format=output_format,
            poll_interval_seconds=poll_interval_seconds,
            timeout_seconds=timeout_seconds,
            rate_limiter=rate_limiter,
        )

    @staticmethod
    def _normalize_quality(value):
        normalized = str(value or "medium").strip().lower()
        if normalized not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError(
                "GPT Image 2.5 quality must be low, medium, high, xhigh or max"
            )
        return normalized

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths=None,
        aspect_ratio: Optional[str] = "16:9",
        image_size: Optional[str] = None,
        quality: Optional[str] = None,
        **kwargs,
    ) -> ImageOutput:
        references = list(reference_image_paths or [])
        if len(references) > 16:
            raise ValueError("GPT Image 2.5 accepts at most 16 reference images")
        if aspect_ratio is not None and aspect_ratio not in self.ASPECT_RATIOS:
            raise ValueError(f"Unsupported GPT Image 2.5 aspect ratio: {aspect_ratio}")
        resolution = self._normalize_resolution(image_size or self.resolution)
        quality = self._normalize_quality(
            quality or kwargs.get("image_quality") or self.quality
        )
        payload = {
            "prompt": prompt,
            "resolution": resolution,
            "quality": quality,
            "output_format": self.output_format,
        }
        if aspect_ratio:
            payload["aspect_ratio"] = aspect_ratio
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=max(self.timeout_seconds + 60, 3600))
        ) as session:
            model = self.edit_model if references else self.text_to_image_model
            if references:
                payload["images"] = [
                    await self._upload_asset(session, path) for path in references
                ]
            request_id = uuid.uuid4().hex[:12]
            submitted = await self._submit_prediction(
                session, model, payload, request_id
            )
            completed = await self._complete_prediction(session, submitted)
            fmt, data = self._pick_output(completed)
            usage = {
                "prediction_id": submitted["id"],
                "request_id": request_id,
                "model": model,
                "reference_image_count": len(references),
                "resolution": resolution,
                "quality": quality,
                "aspect_ratio": aspect_ratio,
                "output_count": 1,
            }
            self.usage_records.append(usage)
            logging.info(
                "WAVESPEED_GPT_IMAGE_25_USAGE %s", json.dumps(usage, sort_keys=True)
            )
            return ImageOutput(fmt=fmt, ext=self.output_format, data=data)
