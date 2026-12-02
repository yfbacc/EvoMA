"""Read finalized writer policy rows and check the fixed-slot input contract."""


from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from training.shared.identifiers import WRITER_VARIANT, training_fields
from training.shared.samples import data_root, resolve_paths
from agentic_memory.prompts.slim import TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT


CATEGORIES = ("character", "environment", "noteworthy")


TRAINING_FIELDS = (
    "sample_id",
    "case_name",
    "shot_idx",
    "split",
    "source_sample_path",
    "capture_root",
    "writer_messages",
    "writer_images",
    "index",
)


ALLOWED_ROW_FIELDS = (*TRAINING_FIELDS, "variant", "category_reward_target")


FORBIDDEN_POLICY_FIELDS = {
    "ground_truth",
    "teacher_writer",
    "teacher_verifier",
    "teacher_verifier_v2",
    "gold_proposals",
    "gold_proposals_v2",
    "gold_writes_direct_v1",
    "controller_resolutions_direct_v1",
    "teacher_feature_set",
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# The original train and dev exports use the same frozen prompt. New exports
# can use the final production prompt with the same fixed-slot schema.
FROZEN_WRITER_PROMPT_DIGESTS = {
    "13148ccb54214a95353a6f1ef0e41ce2563bee64484538b675754b5b65443212",  # Paper training export
    "bf84a00d885a169d7041db784fb3e884c15156481d3b1fee32f75ed6b311a3cf",  # Original production export
    "db9b80b39b750fc9ad291e6e1ea5f9c1d0718cd7d4a323823a6be4223b3dcc6f",  # Paper export with public role names
}


def sanitize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    row = resolve_paths(training_fields(row), data_root())
    missing = [
        field
        for field in (*TRAINING_FIELDS, "category_reward_target")
        if field not in row
    ]
    if missing:
        raise ValueError(f"direct policy row is missing fields: {missing}")
    unknown = set(row) - set(ALLOWED_ROW_FIELDS)
    if unknown:
        raise ValueError(f"direct policy row has unknown fields: {sorted(unknown)}")
    if FORBIDDEN_POLICY_FIELDS & set(row):
        raise AssertionError("teacher/direct-gold fields leaked into policy row")
    clean = {
        field: copy.deepcopy(row[field])
        for field in ALLOWED_ROW_FIELDS
        if field in row
    }
    if clean.get("variant") != WRITER_VARIANT:
        raise ValueError(f"unexpected direct policy variant: {clean.get('variant')!r}")

    messages = clean["writer_messages"]
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("direct writer requires exactly system and user messages")
    if not isinstance(messages[0], Mapping) or messages[0].get("role") != "system":
        raise ValueError("direct writer system message is malformed")
    writer_prompt = str(messages[0].get("content") or "")
    prompt_digest = hashlib.sha256(writer_prompt.encode("utf-8")).hexdigest()
    if writer_prompt != TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT and prompt_digest not in FROZEN_WRITER_PROMPT_DIGESTS:
        raise ValueError("writer prompt does not match the frozen dataset or production prompt")
    if (
        messages[1].get("role") != "user"
        or not isinstance(messages[1].get("content"), list)
    ):
        raise ValueError("direct writer user message must use multimodal blocks")
    content = messages[1]["content"]
    if not content or content[0].get("type") != "text":
        raise ValueError("direct writer user message must begin with direct JSON")
    direct_input = json.loads(content[0]["text"])
    if set(direct_input) != {
        "current_shot",
        "next_shot",
        "current_state_selections",
        "current_memory",
        "memory_registry",
    }:
        raise ValueError("direct writer input fields do not match production")
    rendered = json.dumps(direct_input, ensure_ascii=False)
    for forbidden in (
        '"state_features"',
        '"proposals"',
        '"reasoning"',
        '"target_state_idx"',
        '"first_frame_desc"',
        '"motion_desc"',
    ):
        if forbidden in rendered:
            raise ValueError(f"legacy direct-input field leaked: {forbidden}")

    images = clean["writer_images"]
    if not isinstance(images, list) or not images:
        raise ValueError("direct writer row has no visual inputs")
    missing_images = [path for path in images if not Path(str(path)).is_file()]
    if missing_images:
        raise FileNotFoundError(f"missing direct media: {missing_images[:3]}")

    target = clean["category_reward_target"]
    if not isinstance(target, Mapping):
        raise ValueError("category_reward_target must be an object")
    mask = target.get("active_category_mask") or {}
    active = list(target.get("active_categories") or [])
    if set(mask) != set(CATEGORIES) or any(
        int(mask[category]) not in {0, 1} for category in CATEGORIES
    ):
        raise ValueError("category target requires a binary three-category mask")
    if active != [category for category in CATEGORIES if int(mask[category])]:
        raise ValueError("active_categories disagree with active_category_mask")
    decisions = target.get("teacher_slot_decisions") or {}
    supervision = target.get("slot_supervision_mask") or {}
    if set(decisions) != set(CATEGORIES) or set(supervision) != set(CATEGORIES):
        raise ValueError("fixed-slot target requires decisions and supervision mask")
    for category in CATEGORIES:
        decision = str(decisions[category])
        supervised = int(supervision[category])
        if decision not in {"KEEP", "WRITE", "MASK"} or supervised not in {0, 1}:
            raise ValueError("invalid fixed-slot teacher target")
        expected = "WRITE" if int(mask[category]) else "KEEP"
        if supervised and decision != expected:
            raise ValueError("supervised slot decision disagrees with category lineage")
        if not supervised and decision != "MASK":
            raise ValueError("unsupervised slot decision must be MASK")
    return clean
