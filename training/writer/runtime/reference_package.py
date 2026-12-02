"""Resolve only retriever-selected logical states into the semantic judge input."""

from __future__ import annotations

from typing import Any, Iterable, Mapping


def _index_catalog(entries: Iterable[Any], index_attr: str) -> dict[int, Any]:
    return {
        int(getattr(entry, index_attr)): entry
        for entry in entries
        if str(getattr(entry, "status", "active")) == "active"
        and int(getattr(entry, index_attr, -1)) >= 0
    }


def _aliases(entry: Any) -> set[str]:
    return {
        str(value)
        for value in (
            getattr(entry, "identifier", ""),
            getattr(entry, "name", ""),
            getattr(entry, "entry_id", ""),
        )
        if value
    }


def _state_index(entry: Any, state_map: Mapping[str, Any]) -> int:
    for key, value in state_map.items():
        if str(key) in _aliases(entry):
            return int(value)
    return int(getattr(entry, "active_state_idx", 0))


def _state(entry: Any, index: int) -> Any:
    match = next(
        (state for state in (getattr(entry, "states", None) or []) if int(state.state_idx) == index),
        None,
    )
    if match is None:
        raise ValueError(f"selected state_{index} is absent from {entry.entry_id}")
    return match


def _reference(entry: Any, state: Any, category: str) -> dict[str, Any]:
    persistent = (
        getattr(entry, "static_features", "")
        if category in {"character", "environment"}
        else getattr(entry, "description", "")
    )
    return {
        "entity": str(getattr(entry, "identifier", "") or entry.name),
        "persistent_description": str(persistent or ""),
        "state_idx": int(state.state_idx),
        "state_description": str(getattr(state, "state_description", "") or ""),
        "state_features": dict(getattr(state, "state_features", {}) or {}),
    }


def selected_reference_package(manager: Any, next_shot: Any) -> dict[str, list[dict[str, Any]]]:
    """Build the exact three-category judge input from the applied retriever plan."""

    chars = _index_catalog(manager.character_memory, "character_idx")
    envs = _index_catalog(manager.environment_memory, "environment_idx")
    notes = _index_catalog(manager.noteworthy_memory, "noteworthy_idx")
    selected: dict[str, list[dict[str, Any]]] = {
        "character": [], "environment": [], "noteworthy": []
    }

    char_map = dict(getattr(next_shot, "character_state_map", None) or {})
    for index in list(getattr(next_shot, "visible_character_idxs", None) or []):
        entry = chars.get(int(index))
        if entry is None:
            raise ValueError(f"retriever selected missing character idx {index}")
        state = _state(entry, _state_index(entry, char_map))
        selected["character"].append(_reference(entry, state, "character"))

    env_index = getattr(next_shot, "env_idx", None)
    if env_index is not None and int(env_index) >= 0:
        entry = envs.get(int(env_index))
        if entry is None:
            raise ValueError(f"retriever selected missing environment idx {env_index}")
        env_map = dict(getattr(next_shot, "env_state_map", None) or {})
        state = _state(entry, _state_index(entry, env_map))
        selected["environment"].append(_reference(entry, state, "environment"))

    note_map = dict(getattr(next_shot, "noteworthy_state_map", None) or {})
    for index in list(getattr(next_shot, "noteworthy_idxs", None) or []):
        entry = notes.get(int(index))
        if entry is None:
            raise ValueError(f"retriever selected missing noteworthy idx {index}")
        state = _state(entry, _state_index(entry, note_map))
        selected["noteworthy"].append(_reference(entry, state, "noteworthy"))
    return selected
