"""Three parallel category-isolated calls for the teacher-reference Judge."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from training.writer.judge.client import (
    QwenClient,
    QwenUsage,
)

from .semantic_protocol import (
    MAX_COMPLETION_TOKENS,
    PROTOCOL_VERSION,
    SYSTEM_PROMPT,
    TeacherReferenceReward,
    build_category_payload,
    build_payload,
    request_content,
    strict_and_reward,
    validate_category_response,
    validate_response,
)
from ..contracts import JUDGED_CATEGORIES as CATEGORIES


@dataclass(frozen=True)
class TeacherReferenceOutcome:
    response: dict[str, Any]
    reward: TeacherReferenceReward
    usage: dict[str, QwenUsage]
    payload: dict[str, dict[str, Any]]
    requested_categories: tuple[str, ...]
    skipped_categories: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": PROTOCOL_VERSION,
            "payload": self.payload,
            "response": self.response,
            "reward": self.reward.as_dict(),
            "usage": {category: usage.as_dict() for category, usage in self.usage.items()},
            "execution": {
                "mode": "positive_payload_only",
                "requested_categories": list(self.requested_categories),
                "skipped_categories": dict(self.skipped_categories),
                "category_evaluation_count": len(self.requested_categories),
            },
        }


class TeacherReferenceEvaluator:
    def __init__(self, client: QwenClient, *, max_concurrency: int = 8) -> None:
        self.client = client
        self._max_concurrency = max(1, int(max_concurrency))
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._resolved: dict[str, dict[str, str]] = {}
        self._inflight: dict[tuple[asyncio.AbstractEventLoop, str], asyncio.Task[Any]] = {}

    def _semaphore_for_running_loop(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    @staticmethod
    def _key(payload: Mapping[str, Any]) -> str:
        canonical = json.dumps(
            dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode()).hexdigest()

    async def _request_category(
        self, *, category: str, payload: Mapping[str, Any], context: Mapping[str, Any]
    ) -> tuple[dict[str, str], QwenUsage]:
        key = self._key(payload)
        if key in self._resolved:
            return self._resolved[key], QwenUsage(
                role="gemini_teacher_reference_text_semantic_set_judge", cache_hit=True
            )

        loop = asyncio.get_running_loop()
        inflight_key = (loop, key)
        task = self._inflight.get(inflight_key)
        if task is None:
            async def request() -> tuple[dict[str, str], QwenUsage]:
                validation_error = ""
                for schema_retry in range(2):
                    content = request_content(payload)
                    if validation_error:
                        content.append({
                            "type": "text",
                            "text": (
                                "VALIDATION_REPAIR: Your previous JSON was rejected: "
                                f"{validation_error}. Re-evaluate the same CATEGORY and "
                                "return exactly {\"match\":\"YES|NO\",\"reason\":\"brief "
                                "non-empty reason\"}. Do not add any field."
                            ),
                        })
                    async with self._semaphore_for_running_loop():
                        response, usage = await self.client.request_json(
                            role="gemini_teacher_reference_text_semantic_set_judge",
                            system_prompt=SYSTEM_PROMPT,
                            content=content,
                            context={
                                **dict(context), "category": category,
                                "judge_protocol": PROTOCOL_VERSION,
                                "schema_retry": schema_retry,
                            },
                            max_output_tokens=MAX_COMPLETION_TOKENS,
                        )
                    try:
                        clean = validate_category_response(response)
                    except (TypeError, ValueError) as exc:
                        validation_error = f"{type(exc).__name__}: {exc}"
                        if schema_retry == 0:
                            continue
                        raise
                    self._resolved[key] = clean
                    return clean, usage
                raise RuntimeError("unreachable schema-repair state")

            task = loop.create_task(request())
            self._inflight[inflight_key] = task
        try:
            return await task
        finally:
            if task.done():
                self._inflight.pop(inflight_key, None)

    async def score(
        self,
        *,
        teacher_feature_set: Mapping[str, Any],
        candidate_references: Mapping[str, Any],
        context: Mapping[str, Any],
        judge_categories: Iterable[str] | None = None,
        skipped_reasons: Mapping[str, str] | None = None,
    ) -> TeacherReferenceOutcome:
        requested_set = (
            set(CATEGORIES) if judge_categories is None else set(judge_categories)
        )
        if not requested_set.issubset(CATEGORIES):
            raise ValueError(
                f"invalid lazy-Judge categories: {sorted(requested_set.difference(CATEGORIES))}"
            )
        requested = tuple(
            category for category in CATEGORIES if category in requested_set
        )
        reasons = {
            str(category): str(reason)
            for category, reason in dict(skipped_reasons or {}).items()
        }
        expected_skipped = set(CATEGORIES).difference(requested_set)
        if set(reasons) != expected_skipped:
            raise ValueError(
                "skipped_reasons must describe exactly the categories not sent to Judge"
            )
        if any(not reason.strip() for reason in reasons.values()):
            raise ValueError("lazy-Judge skip reasons must be non-empty")

        payloads = build_payload(
            teacher_feature_set=teacher_feature_set, candidate_references=candidate_references
        )
        results = await asyncio.gather(*(
            self._request_category(
                category=category,
                payload=build_category_payload(
                    category=category,
                    teacher_feature_set=teacher_feature_set,
                    candidate_references=candidate_references,
                ),
                context=context,
            )
            for category in requested
        ))
        actual = {
            category: result[0]
            for category, result in zip(requested, results, strict=True)
        }
        response = validate_response({
            category: actual.get(category) or {
                "match": "NO",
                "reason": (
                    "LAZY_JUDGE_SKIPPED: "
                    f"{reasons[category]}; positive payload reward is unreachable."
                ),
            }
            for category in CATEGORIES
        })
        usage = {
            category: result[1]
            for category, result in zip(requested, results, strict=True)
        }
        return TeacherReferenceOutcome(
            response=response,
            reward=strict_and_reward(response),
            usage=usage,
            payload=payloads,
            requested_categories=requested,
            skipped_categories=reasons,
        )
