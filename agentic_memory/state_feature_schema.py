"""Structured state feature schema for agentic memory states."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional, Set, Union

StateFeatureValue = Optional[Union[bool, str, List[str]]]
MemoryType = Literal["character", "environment", "noteworthy"]
STRUCTURED_STATE_MEMORY_TYPES: Set[str] = {"character"}

STATE_FEATURE_KEYS_PATH = os.path.join(
    os.path.dirname(__file__),
    "state_feature_keys.json",
)


@lru_cache(maxsize=1)
def state_feature_key_library() -> Dict[str, Dict[str, Any]]:
    """Load the structured state key library from the single JSON source."""
    with open(STATE_FEATURE_KEYS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    library: Dict[str, Dict[str, Any]] = {}
    for memory_type in ("character", "environment", "noteworthy"):
        section = raw.get(memory_type) or {}
        text_keys = _clean_key_list(section.get("text_detail_keys"))
        bool_keys = _clean_key_list(section.get("boolean_keys"))
        library[memory_type] = {
            "text_detail_keys": text_keys,
            "boolean_keys": bool_keys,
        }
    return library


def _clean_key_list(raw: Any) -> List[str]:
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    seen: Set[str] = set()
    for item in raw:
        key = str(item).strip()
        if key and key not in seen:
            out.append(key)
            seen.add(key)
    return out


def allowed_keys_for(memory_type: str) -> Set[str]:
    section = state_feature_key_library().get(memory_type) or {}
    return set(section.get("text_detail_keys") or []) | set(section.get("boolean_keys") or [])


def state_feature_specs(memory_type: str) -> Dict[str, List[str]]:
    """Return ordered full-tracking key groups for one memory type."""
    section = state_feature_key_library().get(memory_type) or {}
    return {
        "text_detail_keys": list(section.get("text_detail_keys") or []),
        "boolean_keys": list(section.get("boolean_keys") or []),
    }


def uses_structured_state_features(memory_type: str, enabled: bool) -> bool:
    """Return whether structured state features apply to this memory type."""
    return bool(enabled) and str(memory_type or "").lower() in STRUCTURED_STATE_MEMORY_TYPES


def state_feature_field_description(memory_type: MemoryType) -> str:
    section = state_feature_key_library().get(memory_type) or {}
    text_keys = section.get("text_detail_keys") or []
    bool_keys = section.get("boolean_keys") or []
    return (
        f"Complete structured dictionary for the {memory_type}'s current state. "
        f"Include every {memory_type} state key. Text detail keys include "
        f"{', '.join(text_keys) if text_keys else '(none)'}. Boolean keys include "
        f"{', '.join(bool_keys) if bool_keys else '(none)'}. Boolean values may "
        "be true or false only when visually established. Use null when a key is "
        "unknown, not visually decidable, or not applicable."
    )


def render_allowed_state_keys_prompt() -> str:
    """Render the key library for writer / verifier prompts."""
    lines: List[str] = [
        "- Structured state features are enabled only for character memory.",
        "- For character ADD/UPDATE, include every character key listed below "
        "in proposed_state_features.",
        "- For environment and noteworthy memory, do not output "
        "proposed_state_features; those banks continue to use text-only "
        "state descriptions.",
        "- Use null when a key is unknown, not visually decidable, or not "
        "applicable. Use boolean true/false only when the visual evidence or "
        "state text clearly establishes the answer.",
        "- Text values should be concise descriptive phrases in normal sentence "
        "case. Do not write English values in all caps for emphasis.",
        "- For character UPDATE, the structured dictionary is the primary "
        "state-change ledger. Propose or approve UPDATE only when at least "
        "one tracked character key value changes or needs to change compared "
        "with the target base state.",
        "- Character full-tracking key library:",
    ]
    for memory_type in sorted(STRUCTURED_STATE_MEMORY_TYPES):
        section = state_feature_key_library().get(memory_type) or {}
        text_keys = section.get("text_detail_keys") or []
        bool_keys = section.get("boolean_keys") or []
        lines.append(
            f"  - {memory_type} text detail keys: "
            f"{', '.join(text_keys) if text_keys else '(none)'}."
        )
        lines.append(
            f"  - {memory_type} boolean keys: "
            f"{', '.join(bool_keys) if bool_keys else '(none)'}."
        )
    return "\n".join(lines)


def render_dynamic_state_keys_prompt(
    *,
    interactive_benchmark_generation: bool = False,
) -> str:
    """Render the character key library as guidance for dynamic tracking."""
    section = state_feature_key_library().get("character") or {}
    text_keys = section.get("text_detail_keys") or []
    bool_keys = section.get("boolean_keys") or []
    lines = [
        "- Structured state features are enabled only for character memory.",
        "- The character key library below is a reference vocabulary, not a "
        "required schema or an allowlist. Build a detailed and comprehensive "
        "structured visual portrait of the character using fields that each "
        "have a distinct purpose.",
        "- Dynamic field selection controls how the character is described, "
        "NOT how little information is retained. Include stable visible "
        "features even when they are not expected to change during the story.",
        "- Describe the visible character from head to toe when supported: "
        "hair and face presentation, upper and lower clothing or full-body "
        "clothing, outer layers, footwear, hand appearance such as gloves or "
        "bandages, worn accessories or equipment, and persistent body or "
        "clothing conditions. Use separate fields when these categories serve "
        "distinct descriptive purposes.",
        "- For character ADD, describe the visible character as a complete "
        "current visual state, not only as a list of future changes. Clothing "
        "should be split when visible and useful, such as upper-body clothing, "
        "outerwear, lower-body clothing or skirt/dress details, and footwear.",
        "- For character UPDATE, start from the previous character state. "
        "Preserve existing tracked details unless the script or source frames "
        "clearly show that they changed, disappeared, or are no longer "
        "applicable. New evidence should refine or add to the prior state, not "
        "compress unrelated clothing, footwear, accessories, hair, or visible "
        "body condition details into a shorter description.",
        "- If a previously tracked clothing, footwear, accessory, hair, or "
        "visible body condition detail is not visible in the current frame, "
        "keep it when it "
        "remains plausible from the previous state. Remove or change it only "
        "when the script states the change or the source frames clearly show "
        "that the detail no longer applies.",
        "- Do NOT omit an applicable visible category merely because it remains "
        "stable. Omit a field only when the detail is not visible, cannot be "
        "determined, is not applicable, or would duplicate another field "
        "without adding a distinct descriptive purpose.",
        "- Prefer a reference key when it accurately represents the visual "
        "information. Create a new descriptive lower_snake_case key when the "
        "library does not provide a clear, non-overlapping field.",
        "- Do NOT create multiple fields for the same visual fact. Keep each "
        "field focused on one stable category of information, and reuse the "
        "same field name across that character's states.",
        "- Choose field granularity from descriptive purpose and continuity "
        "needs. Keep one broad field when it clearly describes one coherent "
        "visual category; split it into focused fields when it combines "
        "different garments, body regions, layers, sides, or conditions that "
        "should be described or preserved separately.",
        "- Name a field for the visual category it tracks, not for its current "
        "value. Update the value when the state changes instead of creating a "
        "new value-specific key.",
        "- A text field and a related boolean field may coexist only when they "
        "serve different purposes, such as detailed appearance and explicit "
        "presence. Do NOT add a boolean that merely repeats the text value.",
        "- Keep character fields limited to persistent visible appearance. Do "
        "NOT create fields for pose, camera framing, current location, motion, "
        "gait, blocking, shot composition, or independent held, carried, "
        "operated, or nearby objects. Hand "
        "details may describe visible hands, gloves, bandages, dirt, injuries, "
        "or worn handwear, but not the separate object being held.",
        "- General examples: describe upper clothing and trousers in separate "
        "fields when both are visible; describe an outer coat separately from "
        "the clothing beneath it; use left_footwear_details and "
        "right_footwear_details when the two sides have different visible "
        "conditions. Do NOT output both footwear_details and shoe_details for "
        "the same information. Keep headwear_details as the key when its value "
        "changes; do not create a value-specific key such as wet_hat_details.",
        "- For environment and noteworthy memory, do not output "
        "proposed_state_features; those banks continue to use text-only "
        "state descriptions.",
        "- Values may be specific descriptive text, boolean true/false, a list "
        "of descriptive text values, or null when unknown or not applicable. "
        "Text values should contain enough visual detail to reconstruct the "
        "character's current appearance.",
        "- Text values should use normal sentence case. Do not write English "
        "values in all caps for emphasis.",
        "- Character reference text detail keys: "
        + (", ".join(text_keys) if text_keys else "(none)") + ".",
        "- Character reference boolean keys: "
        + (", ".join(bool_keys) if bool_keys else "(none)") + ".",
    ]
    if interactive_benchmark_generation:
        lines.extend([
            "- Interactive dynamic tracking: base field selection only on the "
            "story context revealed so far. Do NOT invent fields for unseen "
            "future events or unrevealed character conditions.",
            "- Within the currently revealed context, describe the character's "
            "visible appearance comprehensively, including stable clothing and "
            "identifying presentation that may never change.",
            "- During character UPDATE, add a new field when newly revealed "
            "script information or current visual evidence introduces a "
            "distinct continuity category that existing fields cannot represent "
            "accurately. Preserve existing fields that remain valid.",
        ])
    else:
        lines.extend([
            "- Full-script dynamic tracking: use the available script to choose "
            "a detailed field set that comprehensively represents the "
            "character's initial visible appearance, the stable features that "
            "must remain consistent, and the meaningful appearance categories "
            "that change during the story.",
            "- Anticipate a later change by selecting an appropriate field name, "
            "but store only the character's current visible value in each state. "
            "Do NOT place future values or future completed conditions in the "
            "initial state.",
        ])
    return "\n".join(lines)


def _clean_feature_value(value: Any, *, expect_bool: bool = False) -> StateFeatureValue:
    if value is None:
        return None
    if isinstance(value, bool):
        return value if expect_bool else None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.lower() in {"null", "none", "unknown", "n/a", "not applicable"}:
            return None
        if expect_bool:
            lowered = text.lower()
            if lowered in {"true", "yes", "1"}:
                return True
            if lowered in {"false", "no", "0"}:
                return False
            return None
        return text
    if expect_bool:
        return None
    if isinstance(value, list):
        items = [str(v).strip() for v in value if str(v).strip()]
        return items or None
    return None


def normalize_state_features(
    memory_type: MemoryType,
    raw: Any,
) -> Dict[str, StateFeatureValue]:
    """Keep only allowed bool/string/list/null feature values.

    This compatibility helper preserves the historical partial-dictionary
    behavior. Use ``complete_state_features`` for structured full tracking.
    """
    if not isinstance(raw, dict):
        return {}
    specs = state_feature_specs(memory_type)
    allowed = set(specs["text_detail_keys"]) | set(specs["boolean_keys"])
    bool_keys = set(specs["boolean_keys"])
    out: Dict[str, StateFeatureValue] = {}
    for key, value in raw.items():
        if key not in allowed:
            continue
        cleaned = _clean_feature_value(value, expect_bool=key in bool_keys)
        if cleaned is not None or value is None:
            out[key] = cleaned
    return out


def complete_state_features(
    memory_type: MemoryType,
    raw: Any,
) -> Dict[str, StateFeatureValue]:
    """Return a full dictionary containing every allowed key for memory_type."""
    section = state_feature_specs(memory_type)
    ordered_keys = section["text_detail_keys"] + section["boolean_keys"]
    partial = normalize_state_features(memory_type, raw)
    return {key: partial.get(key) for key in ordered_keys}


_DYNAMIC_KEY_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def normalize_dynamic_state_features(raw: Any) -> Dict[str, StateFeatureValue]:
    """Keep valid dynamic character keys and supported JSON-friendly values."""
    if not isinstance(raw, dict):
        return {}
    bool_keys = set(state_feature_specs("character")["boolean_keys"])
    out: Dict[str, StateFeatureValue] = {}
    for raw_key, value in raw.items():
        if not isinstance(raw_key, str):
            continue
        key = raw_key.strip()
        if not _DYNAMIC_KEY_PATTERN.fullmatch(key):
            continue
        expect_bool = key in bool_keys or key.startswith(("has_", "is_"))
        cleaned = _clean_feature_value(value, expect_bool=expect_bool)
        if cleaned is not None or value is None:
            out[key] = cleaned
    return out


def merge_dynamic_state_features(
    before: Any,
    proposed: Any,
    removed_keys: Any = None,
) -> Dict[str, StateFeatureValue]:
    """Apply a dynamic proposal to an inherited character feature dictionary."""
    merged = normalize_dynamic_state_features(before)
    merged.update(normalize_dynamic_state_features(proposed))
    if isinstance(removed_keys, list):
        for raw_key in removed_keys:
            if isinstance(raw_key, str):
                key = raw_key.strip()
                if _DYNAMIC_KEY_PATTERN.fullmatch(key):
                    merged.pop(key, None)
    return merged


def dynamic_state_feature_changed_keys(before: Any, after: Any) -> List[str]:
    """Compare dynamic dictionaries across the union of their field names."""
    before_clean = normalize_dynamic_state_features(before)
    after_clean = normalize_dynamic_state_features(after)
    ordered_keys = list(before_clean)
    ordered_keys.extend(key for key in after_clean if key not in before_clean)
    return [
        key for key in ordered_keys
        if before_clean.get(key) != after_clean.get(key)
        or (key in before_clean) != (key in after_clean)
    ]


def normalize_character_state_features(
    raw: Any,
    *,
    full_dictionary_tracking: bool,
) -> Dict[str, StateFeatureValue]:
    """Normalize character features for the configured structured mode."""
    if full_dictionary_tracking:
        return complete_state_features("character", raw)
    return normalize_dynamic_state_features(raw)


def state_feature_changed_keys(
    memory_type: MemoryType,
    before: Any,
    after: Any,
) -> List[str]:
    """Compare two state feature dicts after full-key completion."""
    before_full = complete_state_features(memory_type, before)
    after_full = complete_state_features(memory_type, after)
    return [
        key for key in before_full
        if before_full.get(key) != after_full.get(key)
    ]


def render_state_features(memory_type: str, features: Dict[str, StateFeatureValue]) -> str:
    """Render structured features as compact debug/fallback text."""
    if not features:
        return ""
    parts: List[str] = []
    for key in sorted(features):
        value = features[key]
        if isinstance(value, bool):
            parts.append(f"{key}={str(value).lower()}")
        elif value is None:
            parts.append(f"{key}=null")
        elif isinstance(value, list):
            parts.append(f"{key}: {', '.join(value)}")
        else:
            parts.append(f"{key}: {value}")
    return "; ".join(parts)


def non_null_state_features(raw: Any) -> Dict[str, StateFeatureValue]:
    """Return state features suitable for prompt display without null values."""
    if not isinstance(raw, dict):
        return {}
    return {
        key: value for key, value in raw.items()
        if isinstance(key, str) and value is not None
    }
