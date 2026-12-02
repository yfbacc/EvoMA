"""Result handling for new WaveSpeed adapters; legacy transports remain unchanged."""

import asyncio
import json
import logging

import aiohttp

from .video_generator_kling_turbo_wavespeed_api import WaveSpeedRiskControlError


class WaveSpeedPredictionError(RuntimeError):
    def __init__(self, prediction):
        self.prediction = prediction
        super().__init__(f"WaveSpeed prediction failed: {prediction}")


class WaveSpeedResultMixin:
    def _headers(self, *, json_content=False):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": f"longvideogen-{type(self).__name__}/1.0",
        }
        if json_content:
            headers["Content-Type"] = "application/json"
        return headers

    @staticmethod
    def _terminal_result(prediction):
        status = str(prediction.get("status", "")).lower()
        if status in {"completed", "succeeded"}:
            return prediction
        if status in {"failed", "canceled", "cancelled", "timeout", "deleted"}:
            if (
                str(prediction.get("code")) == "1200"
                or "risk control" in str(prediction.get("error", "")).lower()
            ):
                raise WaveSpeedRiskControlError(str(prediction))
            raise WaveSpeedPredictionError(prediction)
        return None

    async def _complete_prediction(self, session, prediction):
        return self._terminal_result(prediction) or await self._poll_prediction(
            session, prediction["id"]
        )

    async def _poll_prediction(self, session, prediction_id):
        start = asyncio.get_running_loop().time()
        errors = 0
        while asyncio.get_running_loop().time() - start <= self.timeout_seconds:
            try:
                async with session.get(
                    f"{self.API_BASE_URL}/predictions/{prediction_id}/result",
                    headers=self._headers(),
                    timeout=aiohttp.ClientTimeout(total=60),
                ) as response:
                    if response.status != 200:
                        if response.status in {400, 401, 403, 404}:
                            raise RuntimeError(
                                f"WaveSpeed result HTTP {response.status} for {prediction_id}"
                            )
                        raise aiohttp.ClientError(
                            f"WaveSpeed result HTTP {response.status}"
                        )
                    body = json.loads(await response.text())
                    prediction = body.get("data", body)
                    result = self._terminal_result(prediction)
                    if result:
                        return result
                    errors = 0
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                ConnectionError,
                OSError,
            ) as exc:
                errors += 1
                logging.warning(
                    "WaveSpeed result polling error %s/5: %s",
                    errors,
                    type(exc).__name__,
                )
                if errors >= 5:
                    raise RuntimeError(
                        f"Cannot poll WaveSpeed prediction {prediction_id}"
                    ) from exc
            await asyncio.sleep(self.poll_interval_seconds)
        raise TimeoutError(
            f"WaveSpeed prediction {prediction_id} timed out after {self.timeout_seconds}s"
        )
