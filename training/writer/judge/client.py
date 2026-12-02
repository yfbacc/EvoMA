"""Cached, retryable requests for the frozen semantic judge."""


from __future__ import annotations
import asyncio
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from openai import AsyncOpenAI


@dataclass(frozen=True)
class QwenUsage:
    role: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    cache_hit: bool = False
    request_id: str = ""
    latency_seconds: float = 0.0
    retry_index: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class QwenClient:
    """OpenAI-compatible DashScope client with cache, retry, and audit log."""

    def __init__(
        self,
        *,
        api_key: str,
        endpoint: str,
        model: str,
        ledger_path: Path,
        cache_dir: Path,
        timeout_seconds: float,
        max_attempts: int,
    ) -> None:
        if not api_key:
            raise ValueError("Qwen API key is empty")
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.ledger_path = ledger_path
        self.cache_dir = cache_dir
        self.timeout_seconds = float(timeout_seconds)
        self.max_attempts = max(1, int(max_attempts))
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _cache_bytes(
        *,
        model: str,
        system_prompt: str,
        content: Sequence[Mapping[str, Any]],
        max_output_tokens: int,
    ) -> bytes:
        return _json_bytes(
            {
                "model": model,
                "system_prompt": system_prompt,
                "content": list(content),
                "max_output_tokens": max_output_tokens,
            }
        )

    def _append_ledger(self, value: Mapping[str, Any]) -> None:
        line = (json.dumps(dict(value), ensure_ascii=False) + "\n").encode("utf-8")
        descriptor = os.open(
            self.ledger_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o660,
        )
        try:
            os.write(descriptor, line)
        finally:
            os.close(descriptor)

    async def request_json(
        self,
        *,
        role: str,
        system_prompt: str,
        content: Sequence[Mapping[str, Any]],
        context: Mapping[str, Any],
        max_output_tokens: int,
    ) -> tuple[dict[str, Any], QwenUsage]:
        cache_key = hashlib.sha256(
            self._cache_bytes(
                model=self.model,
                system_prompt=system_prompt,
                content=content,
                max_output_tokens=max_output_tokens,
            )
        ).hexdigest()
        cache_path = self.cache_dir / cache_key[:2] / f"{cache_key}.json"
        if cache_path.is_file():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            usage = QwenUsage(role=role, cache_hit=True)
            self._append_ledger(
                {
                    "timestamp": time.time(),
                    **dict(context),
                    **usage.as_dict(),
                    "model": self.model,
                    "cache_key": cache_key,
                    "status": "local_cache_hit",
                }
            )
            return dict(cached["response"]), usage

        last_error: BaseException | None = None
        for retry_index in range(self.max_attempts):
            started = time.monotonic()
            attempt_usage: QwenUsage | None = None
            try:
                async with AsyncOpenAI(
                    api_key=self.api_key,
                    base_url=self.endpoint,
                    timeout=self.timeout_seconds,
                    max_retries=0,
                ) as client:
                    response = await client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": list(content)},
                        ],
                        temperature=0.0,
                        max_completion_tokens=max_output_tokens,
                        response_format={"type": "json_object"},
                    )
                provider_usage = response.usage
                if provider_usage is None:
                    raise RuntimeError("Qwen response has no token usage metadata")
                prompt_details = getattr(provider_usage, "prompt_tokens_details", None)
                completion_details = getattr(
                    provider_usage, "completion_tokens_details", None
                )
                attempt_usage = QwenUsage(
                    role=role,
                    prompt_tokens=int(provider_usage.prompt_tokens or 0),
                    completion_tokens=int(provider_usage.completion_tokens or 0),
                    cached_prompt_tokens=int(
                        getattr(prompt_details, "cached_tokens", 0) or 0
                    ),
                    reasoning_tokens=int(
                        getattr(completion_details, "reasoning_tokens", 0) or 0
                    ),
                    cache_hit=False,
                    request_id=str(getattr(response, "id", "") or ""),
                    latency_seconds=time.monotonic() - started,
                    retry_index=retry_index,
                )
                raw = response.choices[0].message.content or ""
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("Qwen response JSON must be an object")
                _atomic_json(cache_path, {"response": parsed})
                self._append_ledger(
                    {
                        "timestamp": time.time(),
                        **dict(context),
                        **attempt_usage.as_dict(),
                        "model": self.model,
                        "cache_key": cache_key,
                        "status": "ok",
                    }
                )
                return parsed, attempt_usage
            except BaseException as exc:
                last_error = exc
                usage_fields = (
                    attempt_usage.as_dict()
                    if attempt_usage is not None
                    else {"role": role, "retry_index": retry_index}
                )
                self._append_ledger(
                    {
                        "timestamp": time.time(),
                        **dict(context),
                        **usage_fields,
                        "model": self.model,
                        "cache_key": cache_key,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "provider_response_received": attempt_usage is not None,
                        "latency_seconds": time.monotonic() - started,
                    }
                )
                if retry_index + 1 < self.max_attempts:
                    await asyncio.sleep(min(8.0, 2.0**retry_index))
        assert last_error is not None
        raise RuntimeError(
            f"Qwen {role} failed after {self.max_attempts} attempts: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error


def _json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temporary, path)
