"""Frozen text-only semantic-set Judge protocol and strict category reward."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from training.shared.identifiers import JUDGE_PROTOCOL as PROTOCOL_VERSION

from ..contracts import JUDGED_CATEGORIES as CATEGORIES

MODEL = "qwen3.7-plus"
ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MAX_COMPLETION_TOKENS = 4096
EXPECTED_SYSTEM_PROMPT_SHA256 = (
    "cb568cfec90f042be581c829c596a1f631026b8868e17afa1b0d17ff488f58ff"
)

SYSTEM_PROMPT = """[Role]
Act as a strict text-only semantic-set Judge for one agentic-memory category. Compare the candidate references only with the Gemini teacher references supplied in the request.

[Task]
For CATEGORY, decide whether both lists contain exactly the same semantic entities and whether each aligned candidate reference preserves the teacher's material current-state information needed for later visual continuity, using only the supplied text fields.

[Rules]
1. IDs are local labels and may differ, especially after ADD. Never require ID-string equality. Silently align references one-to-one by semantic identity using the entity name/type, stable identity or design, location identity, and persistent relations. A mutable-state difference does not create a different entity, and a similar state alone does not establish identity.
2. The entity sets match only when the lists have equal size and a complete one-to-one alignment. Any missing, extra, duplicate, or unmatched reference entity makes the result NO. Two empty lists match. Count reference entries, not nouns or objects merely mentioned inside their descriptions.
3. For each aligned pair, jointly read all non-empty persistent_description and state_description text. Empty fields impose no requirement. Do not require the same fact to appear under the same field name.
4. Resolve mutable-state evidence from the text. Treat state_description as the resolved current state when it directly conflicts with historical state wording inside persistent_description. Use persistent_description primarily for stable identity/design, persistent relations, and otherwise-unresolved history. A clear transition or current-state clause overrides an earlier state clause; do not cherry-pick obsolete wording as a conflict.
5. YES requires the candidate text to preserve every teacher fact that is material to semantic entity identity or later visual continuity. Material facts include the substantive current-state result of durable changes and exact values when they distinguish that result, such as entity count, color, material, shape, texture, contents, open/closed or on/off state, intact/damaged/repaired state, wetness, injury, clothing or accessory changes, position changes, and persistent relations. Candidate silence about a material fact is missing evidence and makes the result NO. Broad similarity cannot replace a material specific value, and one shared general state cannot cover an omitted material change.
6. Do not require exhaustive reproduction of teacher wording or incidental detail. Allow paraphrases, reordered wording, compressed summaries, and different levels of detail. Omission of static, decorative, stylistic, redundant, transient, or otherwise non-continuity-critical detail is neutral. A concise candidate may summarize multiple compatible teacher details in one statement when it still preserves the material current-state result.
7. Interpret temporal wording carefully. Distinguish history or transition from the final current state: an object may remain broken underneath a stated repair, and a previous state may be mentioned before a clear “now” state. Judge the resolved current state from the supplied text as a whole.
8. Gemini is ground truth. Judge only CATEGORY and the two supplied lists. Do not infer or require any field that is absent from the payload. Do not use another category, target-shot text, unseen memory, rendering quality, or the selection process. Keep the reason brief and cite the decisive missing fact, conflict, extra/missing entity, or complete match.

[Output]
Return JSON only with exactly:
{"match":"YES","reason":""}
match must be exactly YES or NO. reason must be non-empty and brief."""


def system_prompt_sha256() -> str:
    return hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def assert_frozen_prompt() -> None:
    actual = system_prompt_sha256()
    if actual != EXPECTED_SYSTEM_PROMPT_SHA256:
        raise RuntimeError(
            "semantic judge prompt drift: "
            f"expected {EXPECTED_SYSTEM_PROMPT_SHA256}, got {actual}"
        )


def _normalized_reference(value: Mapping[str, Any]) -> dict[str, str]:
    """Keep only text evidence shared by the teacher and direct policy."""

    entity = str(value.get("entity") or value.get("name") or "")
    return {
        "entity_id": str(value.get("entity_id") or entity),
        "entity": entity,
        "persistent_description": str(value.get("persistent_description") or ""),
        "state_description": str(value.get("state_description") or ""),
    }


def normalize_feature_set(value: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    return {
        category: [
            _normalized_reference(reference)
            for reference in value.get(category) or []
            if isinstance(reference, Mapping)
        ]
        for category in CATEGORIES
    }


def build_category_payload(
    *, category: str, teacher_feature_set: Mapping[str, Any],
    candidate_references: Mapping[str, Any],
) -> dict[str, Any]:
    if category not in CATEGORIES:
        raise ValueError(f"invalid Judge category: {category}")
    teacher = normalize_feature_set(teacher_feature_set)
    candidate = normalize_feature_set(candidate_references)
    return {
        "CATEGORY": category,
        "GEMINI_TEACHER_REFERENCES": teacher[category],
        "CANDIDATE_REFERENCES": candidate[category],
    }


def build_payload(
    *, teacher_feature_set: Mapping[str, Any], candidate_references: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Return the three independent category requests used by one score."""

    return {
        category: build_category_payload(
            category=category,
            teacher_feature_set=teacher_feature_set,
            candidate_references=candidate_references,
        )
        for category in CATEGORIES
    }


def request_content(payload: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"type": "text", "text": json.dumps(dict(payload), ensure_ascii=False)}]


def validate_category_response(value: Mapping[str, Any]) -> dict[str, str]:
    if set(value) != {"match", "reason"}:
        raise ValueError("invalid category response schema")
    match = value.get("match")
    reason = value.get("reason")
    if match not in {"YES", "NO"}:
        raise ValueError("invalid category match")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("invalid category reason")
    return {"match": str(match), "reason": reason.strip()}


def validate_response(value: Mapping[str, Any]) -> dict[str, Any]:
    if set(value) != set(CATEGORIES):
        raise ValueError("teacher-reference Judge response has invalid categories")
    clean: dict[str, Any] = {}
    for category in CATEGORIES:
        item = value.get(category)
        if not isinstance(item, Mapping):
            raise ValueError(f"invalid {category} response value")
        clean[category] = validate_category_response(item)
    return clean


@dataclass(frozen=True)
class TeacherReferenceReward:
    reward: float
    character: float
    environment: float
    noteworthy: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def strict_and_reward(response: Mapping[str, Any]) -> TeacherReferenceReward:
    clean = validate_response(response)
    category = {
        name: float(clean[name]["match"] == "YES") for name in CATEGORIES
    }
    return TeacherReferenceReward(
        reward=category["character"] * category["environment"] * category["noteworthy"],
        character=category["character"],
        environment=category["environment"],
        noteworthy=category["noteworthy"],
    )


assert_frozen_prompt()
