# Video Generator using WaveSpeed API for Kling 2.5 Turbo Pro
# Supports text-to-video, first-frame image-to-video, and first+last-frame
# image-to-video via the Kling last_image field.

import asyncio
import json
import logging
import mimetypes
import random
import uuid
from typing import Any, Dict, List, Optional

import aiohttp

from interfaces.video_output import VideoOutput
from utils.rate_limiter import RateLimiter


class WaveSpeedRiskControlError(RuntimeError):
    """Raised when WaveSpeed accepts a job but rejects it during safety review."""


class WaveSpeedKlingSubmitError(RuntimeError):
    def __init__(self, status: int, response_text: str, provider_code: Any = None):
        self.status = status
        self.response_text = response_text
        self.provider_code = provider_code
        super().__init__(f"Failed to submit prediction: {status} - {response_text}")


class WaveSpeedKlingPredictionError(RuntimeError):
    def __init__(self, prediction: Dict[str, Any]):
        self.prediction = prediction
        prediction_id = prediction.get("id", "unknown")
        status = prediction.get("status", "unknown")
        super().__init__(
            f"Prediction {prediction_id} ended with status={status}: {prediction}"
        )


class VideoGeneratorKlingTurboWavespeedAPI:
    """
    Video generator using Kling 2.5 Turbo Pro via WaveSpeed API.

    Supports:
    - Text-to-video
    - First-frame image-to-video
    - First+last-frame image-to-video (via last_image)
    """

    API_BASE_URL = "https://api.wavespeed.ai/api/v3"
    UPLOAD_URL = "https://api.wavespeed.ai/api/v3/media/upload/binary"
    SUBMIT_MAX_ATTEMPTS = 6
    RETRYABLE_SUBMIT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        api_key: str,
        t2v_model: str = "kwaivgi/kling-v2.5-turbo-pro/text-to-video",
        ff2v_model: str = "kwaivgi/kling-v2.5-turbo-pro/image-to-video",
        flf2v_model: str = "kwaivgi/kling-v2.5-turbo-pro/image-to-video",
        duration: int = 5,
        aspect_ratio: str = "16:9",
        negative_prompt: str = "blur, distort, and low quality",
        guidance_scale: float = 0.5,
        poll_interval_seconds: int = 8,
        timeout_seconds: int = 900,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.api_key = api_key
        self.t2v_model = t2v_model
        self.ff2v_model = ff2v_model
        self.flf2v_model = flf2v_model
        self.duration = duration
        self.aspect_ratio = aspect_ratio
        self.negative_prompt = negative_prompt
        self.guidance_scale = guidance_scale
        self.poll_interval_seconds = poll_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.rate_limiter = rate_limiter

    @property
    def supports_native_voice_control(self) -> bool:
        """Kling 2.5 Turbo Pro does not support voice control."""
        return False

    @property
    def supports_risk_control_prompt_rewrite(self) -> bool:
        """Allow callers to provide an LLM prompt rewriter for safety retries."""
        return True

    def _headers(self, *, json_content: bool = False) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "evoma-wavespeed-kling-2.5-turbo/1.0",
        }
        if json_content:
            headers["Content-Type"] = "application/json"
        return headers

    async def _upload_asset(
        self,
        session: aiohttp.ClientSession,
        file_path: str,
        asset_type: str,
    ) -> str:
        """Upload a local file to WaveSpeed and return the remote URL."""
        if file_path.startswith(("http://", "https://")):
            return file_path

        mime_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
        max_retries = 5
        retry_delay = 2

        for attempt in range(max_retries):
            try:
                with open(file_path, "rb") as f:
                    data = aiohttp.FormData()
                    data.add_field(
                        "file",
                        f,
                        filename=file_path.rsplit("/", 1)[-1],
                        content_type=mime_type,
                    )
                    async with session.post(
                        self.UPLOAD_URL,
                        headers=self._headers(),
                        data=data,
                        timeout=aiohttp.ClientTimeout(total=300),
                    ) as response:
                        response_text = await response.text()
                        if response.status not in (200, 201):
                            raise RuntimeError(
                                f"Failed to upload {asset_type}: "
                                f"{response.status} - {response_text}"
                            )
                        payload = json.loads(response_text)
                        inner = payload.get("data", payload)
                        remote_url = inner.get("download_url") or inner.get("url")
                        if not remote_url:
                            raise RuntimeError(
                                f"Upload succeeded but no URL returned for "
                                f"{asset_type}: {payload}"
                            )
                        logging.info("Uploaded %s: %s -> %s", asset_type, file_path, remote_url)
                        return remote_url
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionResetError) as e:
                if attempt < max_retries - 1:
                    wait_time = min(retry_delay * (2 ** attempt), 30)
                    logging.warning(
                        "WaveSpeed Kling upload failed, retrying in %ds "
                        "(attempt %d/%d): %s: %s",
                        wait_time,
                        attempt + 1,
                        max_retries,
                        type(e).__name__,
                        e,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                raise
            except Exception as e:
                error = str(e).lower()
                retryable = any(
                    kw in error
                    for kw in (
                        "429", "rate limit", "500", "502", "503", "504",
                        "timeout", "connection", "temporarily", "try again",
                    )
                )
                if retryable and attempt < max_retries - 1:
                    wait_time = min(retry_delay * (2 ** attempt), 30)
                    logging.warning(
                        "WaveSpeed Kling transient upload error, retrying in %ds "
                        "(attempt %d/%d): %s",
                        wait_time,
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                raise

        raise RuntimeError(f"Failed to upload {asset_type} after all retries")

    async def _submit_prediction(
        self,
        session: aiohttp.ClientSession,
        model: str,
        payload: Dict[str, Any],
        request_id: str,
    ) -> Dict[str, Any]:
        """Submit a prediction and return the response data."""
        for attempt in range(1, self.SUBMIT_MAX_ATTEMPTS + 1):
            try:
                if self.rate_limiter:
                    await self.rate_limiter.acquire()
                async with session.post(
                    f"{self.API_BASE_URL}/{model}",
                    headers=self._headers(json_content=True),
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as response:
                    response_text = await response.text()
                    logging.info(
                        "WaveSpeed Kling 2.5 submit response request_id=%s model=%s "
                        "attempt=%d/%d status=%d: %s",
                        request_id, model, attempt, self.SUBMIT_MAX_ATTEMPTS,
                        response.status, response_text[:500],
                    )
                    try:
                        result = json.loads(response_text)
                    except json.JSONDecodeError:
                        result = None
                    if response.status not in (200, 201):
                        provider_code = self._provider_code(result)
                        error = WaveSpeedKlingSubmitError(
                            response.status, response_text, provider_code
                        )
                        if (
                            not self._is_retryable_submit_error(response.status, provider_code)
                            or attempt >= self.SUBMIT_MAX_ATTEMPTS
                        ):
                            raise error
                        await self._sleep_before_submit_retry(
                            attempt, request_id, model, error
                        )
                        continue
                    if result is None:
                        raise RuntimeError(
                            "WaveSpeed Kling submit returned invalid JSON "
                            f"request_id={request_id} model={model}: {response_text[:500]}"
                        )
                    inner = result.get("data", result)
                    status = str(inner.get("status", "")).lower()
                    if status in {"failed", "canceled", "cancelled"}:
                        error_text = str(inner.get("error", "")).lower()
                        if str(inner.get("code")) == "1200" or "risk control" in error_text:
                            raise WaveSpeedRiskControlError(
                                f"Prediction {inner.get('id', 'unknown')} ended with "
                                f"status={status}: {inner}"
                            )
                        raise WaveSpeedKlingPredictionError(inner)
                    prediction_id = inner.get("id")
                    if not prediction_id:
                        raise RuntimeError(f"Submit response missing id: {result}")
                    logging.info(
                        "WaveSpeed Kling 2.5 prediction accepted request_id=%s model=%s "
                        "attempt=%d/%d prediction_id=%s",
                        request_id, model, attempt, self.SUBMIT_MAX_ATTEMPTS, prediction_id,
                    )
                    return inner
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionResetError) as error:
                if attempt >= self.SUBMIT_MAX_ATTEMPTS:
                    raise
                await self._sleep_before_submit_retry(attempt, request_id, model, error)
        raise AssertionError("submit retry loop exited unexpectedly")

    @staticmethod
    def _provider_code(result: Any) -> Any:
        if not isinstance(result, dict):
            return None
        inner = result.get("data", result)
        if isinstance(inner, dict):
            return inner.get("code", result.get("code"))
        return result.get("code")

    @classmethod
    def _is_retryable_submit_error(cls, status: int, provider_code: Any) -> bool:
        return str(provider_code) != "1200" and status in cls.RETRYABLE_SUBMIT_STATUSES

    @staticmethod
    def _submit_retry_delay(attempt: int) -> float:
        base_delay = min(5 * (2 ** (attempt - 1)), 60)
        return min(60.0, max(5.0, base_delay * random.uniform(0.8, 1.2)))

    async def _sleep_before_submit_retry(
        self, attempt: int, request_id: str, model: str, error: BaseException
    ) -> None:
        wait_time = self._submit_retry_delay(attempt)
        logging.warning(
            "WaveSpeed Kling 2.5 transient submit error request_id=%s model=%s "
            "attempt=%d/%d retry_in=%.2fs: %s: %s",
            request_id, model, attempt, self.SUBMIT_MAX_ATTEMPTS, wait_time,
            type(error).__name__, error,
        )
        await asyncio.sleep(wait_time)

    async def _poll_prediction(
        self,
        session: aiohttp.ClientSession,
        prediction_id: str,
    ) -> Dict[str, Any]:
        """Poll until the prediction completes, fails, or times out."""
        start = asyncio.get_event_loop().time()
        consecutive_errors = 0
        max_consecutive_errors = 5

        while True:
            elapsed = asyncio.get_event_loop().time() - start
            if elapsed > self.timeout_seconds:
                raise TimeoutError(
                    f"Prediction {prediction_id} timed out after {self.timeout_seconds}s"
                )

            try:
                async with session.get(
                    f"{self.API_BASE_URL}/predictions/{prediction_id}/result",
                    headers=self._headers(),
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    response_text = await response.text()

                    if response.status != 200:
                        consecutive_errors += 1
                        logging.warning(
                            "WaveSpeed Kling poll error (%d/%d): %s - %s",
                            consecutive_errors,
                            max_consecutive_errors,
                            response.status,
                            response_text[:300],
                        )
                        if consecutive_errors >= max_consecutive_errors:
                            raise RuntimeError(
                                f"Too many HTTP errors while polling {prediction_id}"
                            )
                        await asyncio.sleep(min(2 ** consecutive_errors, 30))
                        continue

                    consecutive_errors = 0
                    result = json.loads(response_text)
                    inner = result.get("data", result)
                    status = str(inner.get("status", "")).lower()

                    if status in {"completed", "succeeded"}:
                        logging.info("Prediction %s completed.", prediction_id)
                        return inner
                    if status in {"failed", "canceled", "cancelled"}:
                        error_text = str(inner.get("error", "")).lower()
                        if str(inner.get("code")) == "1200" or "risk control" in error_text:
                            raise WaveSpeedRiskControlError(
                                f"Prediction {prediction_id} ended with "
                                f"status={status}: {inner}"
                            )
                        raise RuntimeError(
                            f"Prediction {prediction_id} ended with "
                            f"status={status}: {inner}"
                        )

                    logging.info(
                        "[wavespeed poll] %s status=%s, elapsed=%ds",
                        prediction_id,
                        status or "unknown",
                        int(elapsed),
                    )
                    await asyncio.sleep(self.poll_interval_seconds)
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, OSError) as e:
                consecutive_errors += 1
                logging.warning(
                    "WaveSpeed Kling poll network error (%d/%d): %s: %s",
                    consecutive_errors,
                    max_consecutive_errors,
                    type(e).__name__,
                    e,
                )
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Too many network errors while polling {prediction_id}"
                    )
                await asyncio.sleep(min(2 ** consecutive_errors, 30))

    @staticmethod
    def _pick_output_url(prediction: Dict[str, Any]) -> str:
        """Extract the video URL from a completed prediction payload."""
        for top_key in ("outputs", "output"):
            value = prediction.get(top_key)
            if isinstance(value, str) and value.startswith("http"):
                return value
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and item.startswith("http"):
                        return item
                    if isinstance(item, dict):
                        for key in ("url", "video", "video_url", "output_url"):
                            url = item.get(key)
                            if isinstance(url, str) and url.startswith("http"):
                                return url
            if isinstance(value, dict):
                nested_outputs = value.get("outputs") or value.get("output")
                if isinstance(nested_outputs, str) and nested_outputs.startswith("http"):
                    return nested_outputs
                if isinstance(nested_outputs, list):
                    for item in nested_outputs:
                        if isinstance(item, str) and item.startswith("http"):
                            return item
                for key in ("url", "video", "video_url", "output_url"):
                    url = value.get(key)
                    if isinstance(url, str) and url.startswith("http"):
                        return url

        for key in ("output_url", "video_url", "result_url", "url"):
            url = prediction.get(key)
            if isinstance(url, str) and url.startswith("http"):
                return url

        raise RuntimeError(f"Unable to find video URL in prediction payload: {prediction}")

    async def generate_single_video(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        resolution: str = "720p",
        aspect_ratio: str = "16:9",
        duration: Optional[int] = None,
        **kwargs,
    ) -> VideoOutput:
        """Generate a single video using Kling 2.5 Turbo Pro via WaveSpeed API.

        Args:
            prompt: Text prompt for video generation.
            reference_image_paths: Reference image paths.
                - 0 images -> text-to-video
                - 1 image  -> first-frame image-to-video
                - 2 images -> first+last-frame image-to-video
            resolution: Unused (kept for interface compatibility).
            aspect_ratio: Aspect ratio for text-to-video.
            duration: Duration in seconds, 5 or 10.

        Returns:
            A :class:`VideoOutput` with ``fmt="url"``.
        """
        del resolution

        if duration is None:
            duration = self.duration

        guidance_scale = kwargs.get("guidance_scale", kwargs.get("cfg_scale", self.guidance_scale))
        negative_prompt = kwargs.get("negative_prompt", self.negative_prompt)
        risk_control_prompt_rewriter = kwargs.get("risk_control_prompt_rewriter")
        selected_aspect_ratio = aspect_ratio or self.aspect_ratio
        num_images = len(reference_image_paths)

        if num_images == 0:
            model = self.t2v_model
        elif num_images == 1:
            model = self.ff2v_model
        else:
            model = self.flf2v_model

        logging.info(
            "Calling Kling 2.5 Turbo Pro (%s) via WaveSpeed with %d reference image(s)...",
            model,
            num_images,
        )

        current_prompt = prompt
        request_id = uuid.uuid4().hex[:12]

        for risk_attempt in range(2):
            try:
                timeout = aiohttp.ClientTimeout(total=max(self.timeout_seconds + 60, 3600))
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    payload: Dict[str, Any] = {
                        "prompt": current_prompt,
                        "duration": duration,
                        "negative_prompt": negative_prompt,
                        "guidance_scale": guidance_scale,
                    }

                    if num_images == 0:
                        payload["aspect_ratio"] = selected_aspect_ratio
                    else:
                        payload["image"] = await self._upload_asset(
                            session,
                            reference_image_paths[0],
                            "image",
                        )
                        if num_images >= 2:
                            payload["last_image"] = await self._upload_asset(
                                session,
                                reference_image_paths[1],
                                "last_image",
                            )

                    submitted = await self._submit_prediction(
                        session,
                        model,
                        payload,
                        request_id if risk_attempt == 0 else f"{request_id}-rewrite",
                    )
                    status = str(submitted.get("status", "")).lower()
                    if status in {"completed", "succeeded"}:
                        completed = submitted
                    else:
                        completed = await self._poll_prediction(session, submitted["id"])

                    video_url = self._pick_output_url(completed)
                    logging.info("WaveSpeed Kling video ready: %s", video_url)
                    return VideoOutput(fmt="url", ext="mp4", data=video_url)
            except WaveSpeedRiskControlError as e:
                if (
                    risk_attempt == 0
                    and callable(risk_control_prompt_rewriter)
                ):
                    retry_prompt = risk_control_prompt_rewriter(current_prompt, str(e))
                    if asyncio.iscoroutine(retry_prompt):
                        retry_prompt = await retry_prompt
                    retry_prompt = str(retry_prompt or "").strip()
                    if retry_prompt and retry_prompt != current_prompt:
                        current_prompt = retry_prompt
                        logging.warning(
                            "WaveSpeed Kling risk-control rejection; retrying once "
                            "with an LLM-rewritten prompt request_id=%s: %s",
                            request_id,
                            e,
                        )
                        continue
                raise

        raise AssertionError("risk-control retry loop exited unexpectedly")

    async def generate_videos(
        self,
        prompts: List[str],
        reference_image_paths_list: List[List[str]],
        resolution: Optional[str] = None,
        duration: Optional[int] = None,
        **kwargs,
    ) -> List[VideoOutput]:
        """Generate multiple videos sequentially."""
        results = []
        for i, (prompt, image_paths) in enumerate(
            zip(prompts, reference_image_paths_list)
        ):
            logging.info("Generating video %d/%d...", i + 1, len(prompts))
            result = await self.generate_single_video(
                prompt=prompt,
                reference_image_paths=image_paths,
                resolution=resolution or "720p",
                duration=duration,
                **kwargs,
            )
            results.append(result)
        return results
