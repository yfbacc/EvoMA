"""Standard Wan2.2 A14B I2V; persisted predictions avoid resubmission on resume."""

import hashlib
import json
from pathlib import Path
from typing import Optional

import aiohttp

from interfaces.video_output import VideoOutput
from .video_generator_kling_turbo_wavespeed_api import VideoGeneratorKlingTurboWavespeedAPI
from .wavespeed_result import WaveSpeedResultMixin


class VideoGeneratorWan22WavespeedAPI(WaveSpeedResultMixin, VideoGeneratorKlingTurboWavespeedAPI):
    MODEL = "wavespeed-ai/wan-2.2/i2v-480p"
    preserve_raw_video = True

    def __init__(self, api_key: str, duration: int = 5, resolution: str = "480p",
                 aspect_ratio: str = "16:9", seed: int = 42,
                 negative_prompt: str = "blur, distort, and low quality",
                 poll_interval_seconds: int = 8, timeout_seconds: int = 1800,
                 rate_limiter=None):
        self._validate(duration, resolution, seed)
        super().__init__(api_key=api_key, t2v_model=self.MODEL, ff2v_model=self.MODEL,
                         flf2v_model=self.MODEL, duration=duration, aspect_ratio=aspect_ratio,
                         negative_prompt=negative_prompt, poll_interval_seconds=poll_interval_seconds,
                         timeout_seconds=timeout_seconds, rate_limiter=rate_limiter)
        self.resolution = resolution
        self.seed = seed
        self.usage_records = []

    @property
    def supports_audio(self):
        return False

    @property
    def supports_risk_control_prompt_rewrite(self):
        return False

    @staticmethod
    def _validate(duration, resolution, seed):
        if type(duration) is not int or duration not in (5, 8):
            raise ValueError("Wan2.2 duration must be 5 or 8 seconds")
        if resolution != "480p":
            raise ValueError("This Wan2.2 endpoint is fixed at 480p")
        if type(seed) is not int or seed < 0:
            raise ValueError("A nonnegative fixed integer seed is required")

    async def generate_single_video(self, prompt: str, reference_image_paths=None,
                                    resolution: Optional[str] = None, duration=None, **kwargs):
        refs = list(reference_image_paths or [])
        if len(refs) != 1 or not prompt.strip():
            raise ValueError("Wan2.2 I2V requires one first frame and a nonempty prompt")
        unsupported = set(kwargs) - {"seed", "negative_prompt", "aspect_ratio"}
        if unsupported:
            raise ValueError(f"Unsupported Wan2.2 parameters: {sorted(unsupported)}")
        first = Path(refs[0])
        shot_idx = int(first.parent.name) if first.parent.name.isdigit() else 0
        seed = kwargs.get("seed", self.seed + shot_idx)
        duration = self.duration if duration is None else duration
        self._validate(duration, resolution or self.resolution, seed)
        payload = dict(prompt=prompt, duration=duration, seed=seed,
                       negative_prompt=kwargs.get("negative_prompt", self.negative_prompt))
        signature = hashlib.sha256(json.dumps({
            "model": self.MODEL, "payload": payload,
            "image_sha256": hashlib.sha256(first.read_bytes()).hexdigest(),
        }, sort_keys=True).encode()).hexdigest()
        record_path = first.parent / "wan22_prediction.json"
        record = json.loads(record_path.read_text()) if record_path.exists() else None
        if record and record["signature"] != signature:
            raise RuntimeError("Wan2.2 inputs changed; use a new shot directory")

        def save(record):
            temp = record_path.with_suffix(".tmp")
            temp.write_text(json.dumps(record, indent=2))
            temp.replace(record_path)

        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout_seconds + 120)) as session:
            if record is None:
                payload["image"] = await self._upload_asset(session, str(first), "image")
                submitted = await self._submit_prediction(session, self.MODEL, payload, signature[:12])
                record = {"signature": signature, "model": self.MODEL,
                          "request": payload, "prediction": submitted}
                save(record)
            completed = await self._complete_prediction(session, record["prediction"])
            record["prediction"] = completed
            save(record)
            self.usage_records.append({"prediction_id": completed["id"], "model": self.MODEL,
                                       "seed": seed, "duration": duration, "resolution": "480p"})
            return VideoOutput(fmt="url", ext="mp4", data=self._pick_output_url(completed))
