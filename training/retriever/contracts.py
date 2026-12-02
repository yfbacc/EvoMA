"""Frozen retriever Qwen3-VL-8B schema and vector-GRPO contracts."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from training.shared.identifiers import (
    RETRIEVER_CONTRACT as TRAINING_CONTRACT_VERSION, RETRIEVER_REWARD as REWARD_VERSION,
    RETRIEVER_VARIANT, training_fields,
)


CATEGORIES = ("character", "environment", "noteworthy")
LAYERS = ("gate", "payload")
SELECT_WEIGHTS = {"character": 1.0, "environment": 2.0, "noteworthy": 1.5}
EMPTY_WEIGHTS = {"character": 2.0, "environment": 1.0, "noteworthy": 1.5}
MATERIAL_EMPTY_TOTAL = 0.3
PURE_EMPTY_TOTAL = 1.0
SELECT_TOTAL = 1.0

PROMPT_BATCH_SIZE = 16
ROLLOUT_N = 8
ROLLOUT_STEPS = 25
POLICY_UPDATE_EPOCHS = 2
LEARNING_RATE = 2e-5
KL_COEFFICIENT = 0.01
CLIP_EPSILON = 0.2
SAVE_FREQUENCY = 1
MILESTONES = frozenset({5, 10, 15, 20, 25})


class RetrieverSchemaError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedRetriever:
    valid: bool
    slots: dict[str, dict[str, Any]]
    error: str = ""


def _strict_json(text: str) -> Any:
    value = json.loads(text.strip())
    return value


def parse_fixed_slots(text: str) -> ParsedRetriever:
    """Parse exactly one JSON object; never retry or repair a completion."""

    try:
        value = _strict_json(text)
        if not isinstance(value, Mapping) or list(value) != list(CATEGORIES):
            raise RetrieverSchemaError(
                "top-level keys must be character, environment, noteworthy in order"
            )
        slots: dict[str, dict[str, Any]] = {}
        for category in CATEGORIES:
            raw = value[category]
            if not isinstance(raw, Mapping) or set(raw) != {"decision", "selections"}:
                raise RetrieverSchemaError(f"{category}: invalid slot fields")
            decision = raw.get("decision")
            selections = raw.get("selections")
            if decision not in {"SELECT", "EMPTY"} or not isinstance(selections, list):
                raise RetrieverSchemaError(f"{category}: invalid decision/selections")
            if (decision == "SELECT") != bool(selections):
                raise RetrieverSchemaError(f"{category}: decision contradicts selections")
            if category == "environment" and len(selections) > 1:
                raise RetrieverSchemaError("environment: at most one selection")
            clean: list[dict[str, int]] = []
            seen: set[int] = set()
            for position, item in enumerate(selections):
                if not isinstance(item, Mapping) or set(item) != {"idx", "state_idx"}:
                    raise RetrieverSchemaError(
                        f"{category}[{position}]: expected idx/state_idx only"
                    )
                idx, state_idx = item.get("idx"), item.get("state_idx")
                if (
                    isinstance(idx, bool)
                    or isinstance(state_idx, bool)
                    or not isinstance(idx, int)
                    or not isinstance(state_idx, int)
                    or idx < 0
                    or state_idx < 0
                ):
                    raise RetrieverSchemaError(f"{category}[{position}]: invalid integer")
                if idx in seen:
                    raise RetrieverSchemaError(f"{category}: duplicate entity idx {idx}")
                seen.add(idx)
                clean.append({"idx": idx, "state_idx": state_idx})
            slots[category] = {"decision": decision, "selections": clean}
        return ParsedRetriever(True, slots)
    except Exception as exc:
        return ParsedRetriever(False, {}, f"{type(exc).__name__}: {exc}")


def canonical_target_slots(
    selections: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, int]]] = {category: [] for category in CATEGORIES}
    seen: set[tuple[str, int]] = set()
    for raw in selections:
        category = str(raw.get("type") or "")
        if category not in grouped:
            raise RetrieverSchemaError(f"invalid target category {category!r}")
        idx, state_idx = int(raw["idx"]), int(raw["state_idx"])
        key = (category, idx)
        if key in seen:
            raise RetrieverSchemaError(f"duplicate target entity {key}")
        seen.add(key)
        grouped[category].append({"idx": idx, "state_idx": state_idx})
    if len(grouped["environment"]) > 1:
        raise RetrieverSchemaError("target selects more than one environment")
    return {
        category: {
            "decision": "SELECT" if grouped[category] else "EMPTY",
            "selections": sorted(
                grouped[category], key=lambda item: (item["idx"], item["state_idx"])
            ),
        }
        for category in CATEGORIES
    }


def category_objective_masses(
    target_slots: Mapping[str, Mapping[str, Any]],
    supervision_mask: Mapping[str, int],
) -> dict[str, float]:
    """Allocate objective mass by teacher family and category.

    The caller applies the sampled-decision split: sampled SELECT assigns
    50/50 to gate/payload; sampled EMPTY assigns the full mass to gate.
    """

    has_select = any(
        int(supervision_mask.get(category, 0))
        and target_slots[category]["decision"] == "SELECT"
        for category in CATEGORIES
    )
    output = {category: 0.0 for category in CATEGORIES}
    for target_decision, weights, family_total in (
        ("SELECT", SELECT_WEIGHTS, SELECT_TOTAL),
        (
            "EMPTY",
            EMPTY_WEIGHTS,
            MATERIAL_EMPTY_TOTAL if has_select else PURE_EMPTY_TOTAL,
        ),
    ):
        active = [
            category
            for category in CATEGORIES
            if int(supervision_mask.get(category, 0))
            and target_slots[category]["decision"] == target_decision
        ]
        denominator = sum(weights[category] for category in active)
        for category in active:
            output[category] = family_total * weights[category] / denominator
    return output


def fixed_slot_rewards(
    parsed: ParsedRetriever,
    *,
    target_slots: Mapping[str, Mapping[str, Any]],
    supervision_mask: Mapping[str, int],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    rewards = {category: {layer: 0.0 for layer in LAYERS} for category in CATEGORIES}
    masks = {category: {layer: 0.0 for layer in LAYERS} for category in CATEGORIES}
    if not parsed.valid:
        return rewards, masks
    for category in CATEGORIES:
        if not int(supervision_mask.get(category, 0)):
            continue
        sampled = parsed.slots[category]
        target = target_slots[category]
        masks[category]["gate"] = 1.0
        rewards[category]["gate"] = (
            1.0 if sampled["decision"] == target["decision"] else -1.0
        )
        if sampled["decision"] == "SELECT":
            masks[category]["payload"] = 1.0
            sampled_set = {
                (int(item["idx"]), int(item["state_idx"]))
                for item in sampled["selections"]
            }
            target_set = {
                (int(item["idx"]), int(item["state_idx"]))
                for item in target["selections"]
            }
            rewards[category]["payload"] = (
                1.0
                if target["decision"] == "SELECT" and sampled_set == target_set
                else -1.0
            )
    return rewards, masks


def vector_group_advantages(
    group_rewards: Sequence[Mapping[str, Mapping[str, float]]],
    group_masks: Sequence[Mapping[str, Mapping[str, float]]],
    *,
    target_slots: Mapping[str, Mapping[str, Any]],
    supervision_mask: Mapping[str, int],
) -> tuple[list[dict[str, dict[str, float]]], dict[str, str]]:
    """Independent N-way z-score per category/layer, mixed outcomes only."""

    advantages = [
        {category: {layer: 0.0 for layer in LAYERS} for category in CATEGORIES}
        for _ in group_rewards
    ]
    status: dict[str, str] = {}
    for category in CATEGORIES:
        for layer in LAYERS:
            name = f"{category}.{layer}"
            positions = [
                index
                for index, mask in enumerate(group_masks)
                if float(mask[category][layer]) > 0.0
            ]
            values = [float(group_rewards[index][category][layer]) for index in positions]
            if len(positions) < 2:
                status[name] = "insufficient"
                continue
            if all(value == 1.0 for value in values):
                status[name] = "all_success"
                continue
            if all(value == -1.0 for value in values):
                status[name] = "all_failure"
                continue
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            scale = math.sqrt(variance)
            if scale <= 0.0:
                status[name] = "zero_variance"
                continue
            status[name] = "normalize"
            for index, value in zip(positions, values, strict=True):
                advantages[index][category][layer] = (value - mean) / scale
    return advantages, status


def sanitize_policy_row(row: Mapping[str, Any]) -> dict[str, Any]:
    row = training_fields(row)
    allowed = {
        "sample_id", "case_name", "shot_idx", "split", "index", "variant",
        "retriever_messages", "retriever_images", "retriever_input", "target_slots",
        "category_supervision_mask", "upstream", "source_capture_path",
    }
    unknown = set(row) - allowed
    if unknown:
        raise ValueError(f"policy row has unknown fields: {sorted(unknown)}")
    required = allowed - {"retriever_images"}
    missing = required - set(row)
    if missing:
        raise ValueError(f"policy row is missing fields: {sorted(missing)}")
    clean = copy.deepcopy(dict(row))
    if clean["variant"] != RETRIEVER_VARIANT:
        raise ValueError("unexpected retriever variant")
    parsed = canonical_target_slots([
        {"type": category, **selection}
        for category in CATEGORIES
        for selection in clean["target_slots"][category]["selections"]
    ])
    if parsed != clean["target_slots"]:
        raise ValueError("target_slots are not canonical")
    mask = clean["category_supervision_mask"]
    if set(mask) != set(CATEGORIES) or any(int(mask[key]) not in {0, 1} for key in CATEGORIES):
        raise ValueError("invalid category supervision mask")
    # Keep all-masked rows so the policy corpus differs from the captured source
    # only by the two dataset exclusions.  The reward/advantage code already
    # treats such a row as zero-signal, so no synthetic EMPTY target is learned.
    if clean.get("retriever_images") not in (None, []):
        raise ValueError("retriever training inputs must be text-only")
    return clean
