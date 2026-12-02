"""Per-state metadata sidecar files for visual memory assets."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Iterable, Optional

from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    CharacterStateInfo,
    EnvironmentMemoryEntry,
    EnvironmentStateInfo,
    NoteworthyMemoryEntry,
    NoteworthyStateInfo,
)

logger = logging.getLogger(__name__)

STATE_METADATA_FILENAME = "state_metadata.json"


def _state_dir_from_versioned_asset(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    asset_dir = os.path.dirname(path)
    if os.path.basename(asset_dir).startswith("version_"):
        return os.path.dirname(asset_dir)
    return asset_dir or None


def _first_existing_state_dir(paths: Iterable[Optional[str]]) -> Optional[str]:
    for path in paths:
        state_dir = _state_dir_from_versioned_asset(path)
        if state_dir:
            return state_dir
    return None


def _latest_version_dir(paths: Iterable[Optional[str]]) -> Optional[str]:
    for path in paths:
        if not path:
            continue
        asset_dir = os.path.dirname(path)
        if os.path.basename(asset_dir).startswith("version_"):
            return asset_dir
    return None


def _dump_metadata(state_dir: Optional[str], payload: Dict[str, Any]) -> None:
    if not state_dir:
        return
    try:
        os.makedirs(state_dir, exist_ok=True)
        path = os.path.join(state_dir, STATE_METADATA_FILENAME)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning("Failed to write state metadata under %s: %s", state_dir, exc)


def _base_payload(
    *,
    memory_type: str,
    entry_id: str,
    name: str,
    identifier: str,
    state: Any,
) -> Dict[str, Any]:
    return {
        "schema_version": 1,
        "memory_type": memory_type,
        "entry_id": entry_id,
        "name": name,
        "identifier": identifier,
        "state_idx": state.state_idx,
        "state_label": getattr(state, "state_label", "") or "",
        "state_description": getattr(state, "state_description", "") or "",
        "original_state_description": (
            getattr(state, "original_state_description", "") or ""
        ),
        "state_features": getattr(state, "state_features", {}) or {},
        "original_state_features": (
            getattr(state, "original_state_features", {}) or {}
        ),
        "changed_keys": list(getattr(state, "changed_keys", []) or []),
        "changed_state_features_before": (
            getattr(state, "changed_state_features_before", {}) or {}
        ),
        "changed_state_features_after": (
            getattr(state, "changed_state_features_after", {}) or {}
        ),
        "version": getattr(state, "version", 0),
        "trigger_description": getattr(state, "trigger_description", None),
        "created_at_shot": getattr(state, "created_at_shot", 0),
        "updated_at_shot": getattr(state, "updated_at_shot", 0),
    }


def write_character_state_metadata(
    entry: CharacterMemoryEntry,
    state: CharacterStateInfo,
) -> None:
    paths = list((state.portrait_paths or {}).values())
    state_dir = _first_existing_state_dir(paths)
    payload = _base_payload(
        memory_type="character",
        entry_id=entry.entry_id,
        name=entry.name,
        identifier=entry.identifier or entry.name,
        state=state,
    )
    payload.update({
        "static_features": entry.static_features,
        "portrait_paths": state.portrait_paths or {},
        "latest_version_dir": _latest_version_dir(paths),
        "entry_metadata": {
            "character_idx": entry.character_idx,
            "active_state_idx": entry.active_state_idx,
            "voice_id": entry.voice_id,
            "voice_description": entry.voice_description,
        },
    })
    _dump_metadata(state_dir, payload)


def write_environment_state_metadata(
    entry: EnvironmentMemoryEntry,
    state: EnvironmentStateInfo,
) -> None:
    state_dir = _state_dir_from_versioned_asset(state.image_path)
    payload = _base_payload(
        memory_type="environment",
        entry_id=entry.entry_id,
        name=entry.name,
        identifier=entry.identifier or entry.name,
        state=state,
    )
    payload.update({
        "static_features": entry.static_features,
        "location_type": entry.location_type,
        "image_path": state.image_path,
        "latest_version_dir": _latest_version_dir([state.image_path]),
        "entry_metadata": {
            "environment_idx": entry.environment_idx,
            "active_state_idx": entry.active_state_idx,
            "permanent_changes": entry.permanent_changes,
        },
    })
    _dump_metadata(state_dir, payload)


def write_noteworthy_state_metadata(
    entry: NoteworthyMemoryEntry,
    state: NoteworthyStateInfo,
) -> None:
    state_dir = _state_dir_from_versioned_asset(state.image_path)
    payload = _base_payload(
        memory_type="noteworthy",
        entry_id=entry.entry_id,
        name=entry.name,
        identifier=entry.identifier or entry.name,
        state=state,
    )
    payload.update({
        "category": entry.category,
        "description": entry.description,
        "image_path": state.image_path,
        "latest_version_dir": _latest_version_dir([state.image_path]),
        "narrative_significance": entry.narrative_significance,
        "attached_character": state.attached_character,
        "is_worn": state.is_worn,
        "mirrors_character_state_idx": state.mirrors_character_state_idx,
        "associated_environment": (
            state.associated_environment or entry.associated_environment
        ),
        "scope_class": state.scope_class,
        "entry_metadata": {
            "noteworthy_idx": entry.noteworthy_idx,
            "active_state_idx": entry.active_state_idx,
            "associated_character": entry.associated_character,
            "associated_environment": entry.associated_environment,
            "initial_state_is_available": entry.initial_state_is_available,
            "planned_future_only": entry.planned_future_only,
            "first_appearance_shot": entry.first_appearance_shot,
            "planning_note": entry.planning_note,
        },
    })
    _dump_metadata(state_dir, payload)


def write_state_metadata_for_entries(memory_type: str, entries: Iterable[Any]) -> None:
    for entry in entries:
        for state in getattr(entry, "states", []) or []:
            if memory_type == "character":
                write_character_state_metadata(entry, state)
            elif memory_type == "environment":
                write_environment_state_metadata(entry, state)
            elif memory_type == "noteworthy":
                write_noteworthy_state_metadata(entry, state)
