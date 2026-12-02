# Image Generator using WaveSpeed API for OpenAI GPT Image 2
#
# Endpoints:
#   POST /api/v3/openai/gpt-image-2/text-to-image
#   POST /api/v3/openai/gpt-image-2/edit
#   GET  /api/v3/predictions/{id}/result

import asyncio
import json
import logging
import mimetypes
import random
import uuid
from typing import Any, Dict, List, Optional

import aiohttp

from interfaces.image_output import ImageOutput
from utils.rate_limiter import RateLimiter


class WaveSpeedImageSubmitError(RuntimeError):
    def __init__(self, status: int, response_text: str, provider_code: Any = None):
        self.status = status
        self.response_text = response_text
        self.provider_code = provider_code
        super().__init__(
            "Failed to submit image prediction: "
            f"{status} - {response_text}"
        )


class WaveSpeedImagePredictionError(RuntimeError):
    def __init__(self, prediction: Dict[str, Any]):
        self.prediction = prediction
        prediction_id = prediction.get("id", "unknown")
        status = prediction.get("status", "unknown")
        super().__init__(
            f"Image prediction {prediction_id} ended with status={status}: {prediction}"
        )


class ImageGeneratorGptImage2WavespeedAPI:
    """Generate images via OpenAI GPT Image 2 on WaveSpeed.

    Supports text-to-image and reference-image edit/composition. The public
    method matches the repository's image generator interface.
    """

    API_BASE_URL = "https://api.wavespeed.ai/api/v3"
    UPLOAD_URL = "https://api.wavespeed.ai/api/v3/media/upload/binary"
    SUBMIT_MAX_ATTEMPTS = 6
    RETRYABLE_SUBMIT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        api_key: str,
        text_to_image_model: str = "openai/gpt-image-2/text-to-image",
        edit_model: str = "openai/gpt-image-2/edit",
        resolution: str = "1k",
        quality: str = "medium",
        output_format: str = "png",
        enable_sync_mode: bool = False,
        enable_base64_output: bool = False,
        poll_interval_seconds: int = 2,
        timeout_seconds: int = 900,
        rate_limiter: Optional[RateLimiter] = None,
    ):
        self.api_key = api_key
        self.text_to_image_model = text_to_image_model
        self.edit_model = edit_model
        self.resolution = self._normalize_resolution(resolution)
        self.quality = self._normalize_quality(quality)
        self.output_format = self._normalize_output_format(output_format)
        self.enable_sync_mode = enable_sync_mode
        self.enable_base64_output = enable_base64_output
        self.poll_interval_seconds = poll_interval_seconds
        self.timeout_seconds = timeout_seconds
        self.rate_limiter = rate_limiter
        # Successful-call audit records are also retained in memory so
        # experiment drivers can attribute provider prediction IDs and pricing
        # inputs to an exact sample/condition without scraping interleaved logs.
        self.usage_records: List[Dict[str, Any]] = []

    @staticmethod
    def _normalize_resolution(value: Optional[str]) -> str:
        if not value:
            return "1k"
        normalized = str(value).strip().lower()
        if normalized not in {"1k", "2k", "4k"}:
            raise ValueError(
                "GPT Image 2 on WaveSpeed supports resolution values: 1k, 2k, 4k"
            )
        return normalized

    @staticmethod
    def _normalize_quality(value: Optional[str]) -> str:
        if not value:
            return "medium"
        normalized = str(value).strip().lower()
        if normalized not in {"low", "medium", "high"}:
            raise ValueError(
                "GPT Image 2 on WaveSpeed supports quality values: low, medium, high"
            )
        return normalized

    @staticmethod
    def _normalize_output_format(value: Optional[str]) -> str:
        if not value:
            return "png"
        normalized = str(value).strip().lower()
        if normalized not in {"png", "jpeg", "webp"}:
            raise ValueError(
                "GPT Image 2 on WaveSpeed supports output_format values: png, jpeg, webp"
            )
        return normalized

    def _headers(self, *, json_content: bool = False) -> Dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "evoma-wavespeed-gpt-image-2/1.0",
        }
        if json_content:
            headers["Content-Type"] = "application/json"
        return headers

    async def _upload_asset(self, session: aiohttp.ClientSession, file_path: str) -> str:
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
                                f"Failed to upload image: {response.status} - {response_text}"
                            )
                        payload = json.loads(response_text)
                        inner = payload.get("data", payload)
                        url = inner.get("download_url") or inner.get("url")
                        if not url:
                            raise RuntimeError(f"Upload response missing URL: {payload}")
                        return url
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionResetError) as e:
                if attempt < max_retries - 1:
                    wait_time = min(retry_delay * (2 ** attempt), 30)
                    logging.warning(
                        "WaveSpeed image upload failed, retrying in %ds "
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
                        "WaveSpeed transient image upload error, retrying in %ds "
                        "(attempt %d/%d): %s",
                        wait_time,
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    await asyncio.sleep(wait_time)
                    continue
                raise
        raise RuntimeError("Failed to upload image after all retries")

    async def _submit_prediction(
        self,
        session: aiohttp.ClientSession,
        model: str,
        payload: Dict[str, Any],
        request_id: str,
    ) -> Dict[str, Any]:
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
                        "WaveSpeed GPT Image 2 submit response "
                        "request_id=%s model=%s attempt=%d/%d status=%d: %s",
                        request_id,
                        model,
                        attempt,
                        self.SUBMIT_MAX_ATTEMPTS,
                        response.status,
                        response_text[:500],
                    )
                    try:
                        result = json.loads(response_text)
                    except json.JSONDecodeError:
                        result = None

                    if response.status not in (200, 201):
                        provider_code = self._provider_code(result)
                        error = WaveSpeedImageSubmitError(
                            response.status,
                            response_text,
                            provider_code,
                        )
                        if not self._is_retryable_submit_error(
                            response.status,
                            provider_code,
                        ):
                            raise error
                        if attempt >= self.SUBMIT_MAX_ATTEMPTS:
                            raise error
                        await self._sleep_before_submit_retry(
                            attempt,
                            request_id,
                            model,
                            error,
                        )
                        continue

                    if result is None:
                        raise RuntimeError(
                            "WaveSpeed image submit returned invalid JSON "
                            f"request_id={request_id} model={model}: {response_text[:500]}"
                        )
                    inner = result.get("data", result)
                    status = str(inner.get("status", "")).lower()
                    if status in {"failed", "canceled", "cancelled"}:
                        raise WaveSpeedImagePredictionError(inner)
                    prediction_id = inner.get("id")
                    if not prediction_id:
                        raise RuntimeError(f"Submit response missing id: {result}")
                    logging.info(
                        "WaveSpeed GPT Image 2 prediction accepted "
                        "request_id=%s model=%s attempt=%d/%d prediction_id=%s",
                        request_id,
                        model,
                        attempt,
                        self.SUBMIT_MAX_ATTEMPTS,
                        prediction_id,
                    )
                    return inner
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                ConnectionResetError,
            ) as error:
                if attempt >= self.SUBMIT_MAX_ATTEMPTS:
                    raise
                await self._sleep_before_submit_retry(
                    attempt,
                    request_id,
                    model,
                    error,
                )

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
        if str(provider_code) == "1200":
            return False
        return status in cls.RETRYABLE_SUBMIT_STATUSES

    @staticmethod
    def _submit_retry_delay(attempt: int) -> float:
        base_delay = min(5 * (2 ** (attempt - 1)), 60)
        return min(60.0, max(5.0, base_delay * random.uniform(0.8, 1.2)))

    async def _sleep_before_submit_retry(
        self,
        attempt: int,
        request_id: str,
        model: str,
        error: BaseException,
    ) -> None:
        wait_time = self._submit_retry_delay(attempt)
        logging.warning(
            "WaveSpeed GPT Image 2 transient submit error "
            "request_id=%s model=%s attempt=%d/%d retry_in=%.2fs: %s: %s",
            request_id,
            model,
            attempt,
            self.SUBMIT_MAX_ATTEMPTS,
            wait_time,
            type(error).__name__,
            error,
        )
        await asyncio.sleep(wait_time)

    async def _poll_prediction(
        self,
        session: aiohttp.ClientSession,
        prediction_id: str,
    ) -> Dict[str, Any]:
        start = asyncio.get_event_loop().time()
        consecutive_errors = 0
        max_consecutive_errors = 10

        while True:
            elapsed = asyncio.get_event_loop().time() - start
            if elapsed > self.timeout_seconds:
                raise TimeoutError(
                    f"Image prediction {prediction_id} timed out after "
                    f"{self.timeout_seconds}s"
                )

            try:
                async with session.get(
                    f"{self.API_BASE_URL}/predictions/{prediction_id}/result",
                    headers=self._headers(),
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    response_text = await response.text()
                    consecutive_errors = 0
                    if response.status != 200:
                        logging.warning(
                            "WaveSpeed GPT Image 2 poll error: %s - %s",
                            response.status,
                            response_text[:300],
                        )
                        await asyncio.sleep(self.poll_interval_seconds)
                        continue

                    result = json.loads(response_text)
                    inner = result.get("data", result)
                    status = str(inner.get("status", "")).lower()
                    if status in {"completed", "succeeded"}:
                        return inner
                    if status in {"failed", "canceled", "cancelled"}:
                        raise WaveSpeedImagePredictionError(inner)
                    await asyncio.sleep(self.poll_interval_seconds)
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, OSError) as e:
                consecutive_errors += 1
                logging.warning(
                    "WaveSpeed GPT Image 2 poll network error (%d/%d): %s: %s",
                    consecutive_errors,
                    max_consecutive_errors,
                    type(e).__name__,
                    e,
                )
                if consecutive_errors >= max_consecutive_errors:
                    raise RuntimeError(
                        f"Too many network errors while polling image prediction "
                        f"{prediction_id}"
                    )
                await asyncio.sleep(min(self.poll_interval_seconds * 2, 30))

    @staticmethod
    @staticmethod
    def _normalize_output_value(value: Any) -> Optional[tuple[str, str]]:
        if not isinstance(value, str) or not value:
            return None
        if value.startswith("http"):
            return "url", value
        if value.startswith("data:") and "," in value:
            return "b64", value.split(",", 1)[1]
        return "b64", value

    @classmethod
    def _pick_output(cls, prediction: Dict[str, Any]) -> tuple[str, str]:
        for key in ("outputs", "output"):
            value = prediction.get(key)
            output = cls._normalize_output_value(value)
            if output:
                return output
            if isinstance(value, list):
                for item in value:
                    output = cls._normalize_output_value(item)
                    if output:
                        return output
                    if isinstance(item, dict):
                        for k in ("url", "image", "image_url", "output_url"):
                            output = cls._normalize_output_value(item.get(k))
                            if output:
                                return output
            if isinstance(value, dict):
                for k in ("url", "image", "image_url", "output_url"):
                    output = cls._normalize_output_value(value.get(k))
                    if output:
                        return output
        for key in ("output_url", "image_url", "result_url", "url"):
            output = cls._normalize_output_value(prediction.get(key))
            if output:
                return output
        raise RuntimeError(f"Unable to find image output in prediction: {prediction}")

    async def generate_single_image(
        self,
        prompt: str,
        reference_image_paths: List[str] = [],
        aspect_ratio: Optional[str] = "16:9",
        image_size: Optional[str] = None,
        quality: Optional[str] = None,
        **kwargs,
    ) -> ImageOutput:
        resolution = self._normalize_resolution(image_size or self.resolution)
        selected_quality = self._normalize_quality(quality or kwargs.get("image_quality") or self.quality)

        logging.info(
            "Calling WaveSpeed GPT Image 2 to generate image "
            "(resolution=%s, quality=%s, aspect_ratio=%s, refs=%d)...",
            resolution,
            selected_quality,
            aspect_ratio,
            len(reference_image_paths),
        )

        timeout = aiohttp.ClientTimeout(total=max(self.timeout_seconds + 60, 3600))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            request_id = uuid.uuid4().hex[:12]
            payload: Dict[str, Any] = {
                "prompt": prompt,
                "resolution": resolution,
                "quality": selected_quality,
                "output_format": self.output_format,
                "enable_sync_mode": self.enable_sync_mode,
                "enable_base64_output": self.enable_base64_output,
            }

            if aspect_ratio:
                payload["aspect_ratio"] = aspect_ratio

            if reference_image_paths:
                payload["images"] = [
                    await self._upload_asset(session, p)
                    for p in reference_image_paths
                ]
                model = self.edit_model
            else:
                model = self.text_to_image_model

            submitted = await self._submit_prediction(
                session,
                model,
                payload,
                request_id,
            )
            status = str(submitted.get("status", "")).lower()
            if status in {"completed", "succeeded"}:
                completed = submitted
            else:
                completed = await self._poll_prediction(session, submitted["id"])
            output_fmt, image_data = self._pick_output(completed)
            usage_record = {
                "prediction_id": submitted["id"],
                "request_id": request_id,
                "model": model,
                "reference_image_count": len(reference_image_paths),
                "resolution": resolution,
                "quality": selected_quality,
                "aspect_ratio": aspect_ratio,
                "output_count": 1,
            }
            self.usage_records.append(dict(usage_record))
            logging.info(
                "WAVESPEED_GPT_IMAGE_2_USAGE %s",
                json.dumps(usage_record, sort_keys=True),
            )
            logging.info("WaveSpeed GPT Image 2 image ready: %s", image_data[:120])
            return ImageOutput(fmt=output_fmt, ext=self.output_format, data=image_data)
