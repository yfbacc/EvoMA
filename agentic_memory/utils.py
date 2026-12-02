"""Shared utilities for the agentic memory package."""

import asyncio
import base64
import hashlib
import logging
import os
import re
from io import BytesIO
from typing import List, Optional

from PIL import Image
from .telemetry import emit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Image resolution / encoding helpers
# ---------------------------------------------------------------------------

# Default max_size for VLM inputs and saved reference frames.
# Frames only need to convey visual content/style, not pixel-level detail.
VLM_MAX_SIZE = 512
SAVE_MAX_SIZE = 512
JPEG_QUALITY = 75

def downscale_frame(img: Image.Image, max_size: int = VLM_MAX_SIZE) -> Image.Image:
    """Return a copy of *img* resized so the longest edge <= *max_size*.

    If already small enough, returns the original unchanged (no copy).
    """
    if max(img.size) <= max_size:
        return img
    thumb = img.copy()
    thumb.thumbnail((max_size, max_size), Image.LANCZOS)
    return thumb


def frame_to_b64(
    img: Image.Image,
    max_size: int = VLM_MAX_SIZE,
    fmt: str = "JPEG",
    quality: int = JPEG_QUALITY,
) -> str:
    """Downscale and encode a PIL image to a base64 JPEG string."""
    thumb = downscale_frame(img, max_size)
    buf = BytesIO()
    # JPEG doesn't support RGBA.
    if fmt == "JPEG" and thumb.mode in ("RGBA", "P", "LA"):
        thumb = thumb.convert("RGB")
    thumb.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def vlm_media_type() -> str:
    """Return the MIME media type used for VLM image payloads."""
    return "image/jpeg"


def frame_to_image_url(
    img: Image.Image, max_size: int = VLM_MAX_SIZE
) -> dict:
    """Return an OpenAI-style ``image_url`` content block."""
    b64 = frame_to_b64(img, max_size)
    mime = vlm_media_type()
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{b64}"},
    }


def file_to_b64(
    image_path: str, max_size: int = VLM_MAX_SIZE
) -> Optional[str]:
    """Load an image file, downscale, and return base64 JPEG data."""
    if not image_path:
        return None
    try:
        import os
        if not os.path.exists(image_path):
            return None
        with Image.open(image_path) as img:
            return frame_to_b64(img, max_size)
    except Exception as e:
        logger.warning("Failed to encode image %s: %s", image_path, e)
        return None


def save_frame(img: Image.Image, path: str) -> None:
    """Save a frame to *path* at original resolution (always PNG, no downscale)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)


async def vlm_invoke_with_retry(
    chat_model,
    messages,
    *,
    max_attempts: int = 3,
    min_wait: float = 5,
    max_wait: float = 60,
    label: str = "VLM call",
    timeout: float = 120,
):
    """Call ``chat_model.ainvoke()`` with exponential-backoff retry.

    Retries on any exception (typically 504/524 server errors)
    and on empty responses.
    Returns the VLM response object on success; raises on final failure.
    """
    last_error = None
    for attempt in range(1, max_attempts + 1):
        try:
            emit("transport_attempt", label=label, attempt=attempt)
            response = await asyncio.wait_for(
                chat_model.ainvoke(messages), timeout=timeout,
            )
            # Treat empty content as a transient failure
            if not response.content or not response.content.strip():
                raise ValueError("VLM returned empty content")
            return response
        except Exception as e:
            emit("transport_error", label=label, attempt=attempt,
                 fallback_reason=type(e).__name__, exhausted=attempt == max_attempts)
            last_error = e
            if attempt < max_attempts:
                wait = min(min_wait * (2 ** (attempt - 1)), max_wait)
                logger.warning(
                    "%s attempt %d/%d failed: %s: %s. Retrying in %.0fs...",
                    label, attempt, max_attempts, type(e).__name__, e, wait,
                )
                await asyncio.sleep(wait)
            else:
                logger.warning(
                    "%s failed after %d attempts: %s: %s",
                    label, max_attempts, type(e).__name__, e,
                )
                raise


def sanitize_filename(raw: str, max_len: int = 120) -> str:
    """Sanitize a string for safe use as a filename component."""
    cleaned = re.sub(r'[\\/:*?"<>|\n\r]', '', raw)
    cleaned = cleaned.replace(' ', '_')
    cleaned = re.sub(r'_+', '_', cleaned).strip('_')
    if len(cleaned) > max_len:
        suffix = hashlib.md5(raw.encode()).hexdigest()[:8]
        cleaned = cleaned[:max_len] + '_' + suffix
    return cleaned or 'unnamed'


def find_entry(target_id: str, store: List) -> Optional[object]:
    """Find an active memory entry by entry_id in *store*."""
    for entry in store:
        if entry.entry_id == target_id and entry.status == "active":
            return entry
    return None


def is_planned_future_noteworthy(item: object) -> bool:
    """Identify a future-only item to exclude from opening-shot initialization.

    Historical exports can mark unavailable states explicitly. The text fallback covers
    cached initial_entities files where the model embedded phrases such as
    "starting at shot 6" in the state text.
    """
    if bool(getattr(item, "planned_future_only", False)):
        return True
    if getattr(item, "initial_state_is_available", True) is False:
        return True

    text = " ".join(
        str(getattr(item, attr, "") or "")
        for attr in ("state_description", "planning_note", "narrative_significance")
    ).lower()
    future_patterns = (
        r"\bstarting\s+(?:at|in|from)\s+shot\s+[1-9]\d*\b",
        r"\bfirst\s+appears?\s+(?:at|in)\s+shot\s+[1-9]\d*\b",
        r"\bappears?\s+(?:later|in\s+shot\s+[1-9]\d*)\b",
        r"\bnot\s+(?:visible|present|available)\s+at\s+(?:the\s+)?start\b",
        r"\bfuture[- ]only\b",
        r"\bafter\s+(?:the\s+)?(?:storm|gust|impact|collision|fall|break|spill|transformation)\b",
    )
    return any(re.search(pattern, text) for pattern in future_patterns)
