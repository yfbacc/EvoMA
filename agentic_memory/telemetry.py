"""Local memory-call diagnostics. Never log images, prompts, or credentials."""

import contextvars
import functools
import json
import logging
import os
import time

_sink = contextvars.ContextVar("memory_telemetry_sink", default=None)
logger = logging.getLogger(__name__)


def emit(event, **fields):
    record = {"event": event, "time": time.time(), **fields}
    logger.info(
        "Memory telemetry %s", json.dumps(record, ensure_ascii=False, default=str)
    )
    path = _sink.get()
    if path:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:
            logger.warning("Could not persist memory telemetry", exc_info=True)


def record_memory_calls(fn):
    @functools.wraps(fn)
    async def wrapped(self, *args, **kwargs):
        root = getattr(self, "working_dir", None)
        token = _sink.set(
            os.path.join(root, "agentic_memory", "request_metrics.jsonl")
            if root
            else None
        )
        try:
            return await fn(self, *args, **kwargs)
        finally:
            _sink.reset(token)

    return wrapped


def request_metrics(messages):
    counts = {"text_chars": 0, "image_count": 0}

    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if value.get("type") in ("image_url", "image"):
                counts["image_count"] += 1
            elif value.get("type") == "text":
                counts["text_chars"] += len(value.get("text", ""))
            elif "content" in value:
                content = value["content"]
                if isinstance(content, str):
                    counts["text_chars"] += len(content)
                else:
                    visit(content)
        elif hasattr(value, "content"):
            visit({"content": value.content})

    visit(messages)
    return counts


def response_metrics(response):
    metadata = getattr(response, "response_metadata", {}) or {}
    return {
        "token_usage": getattr(response, "usage_metadata", None)
        or metadata.get("token_usage")
        or metadata.get("usage"),
        "finish_reason": metadata.get("finish_reason") or metadata.get("stop_reason"),
        "output_chars": len(response.content or ""),
    }
