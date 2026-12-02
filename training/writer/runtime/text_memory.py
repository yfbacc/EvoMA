"""Logical memory materialization matching production action semantics, without images."""

from __future__ import annotations

import copy
import os
from datetime import datetime
from typing import Any

from agentic_memory.handler import (
    _action_associated_environment,
    _action_attached_character,
    _action_is_worn,
    _action_mirrors_character_state_idx,
    _action_scope_class,
    _next_available_memory_index,
)
from agentic_memory.manager import AgenticMemoryManager, _source_frame_time_key
from agentic_memory.state_feature_schema import normalize_character_state_features
from agentic_memory.utils import find_entry, sanitize_filename
from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    CharacterStateInfo,
    EnvironmentMemoryEntry,
    EnvironmentStateInfo,
    MemoryHistoryRecord,
    NoteworthyMemoryEntry,
    NoteworthyStateInfo,
)


def _reason(action: dict[str, Any]) -> str:
    return str(action.get("reason", "") or action.get("reasoning", ""))


def _source_frames(action: dict[str, Any], source_frame_paths: list[str]) -> list[str]:
    selected = str(action.get("source_frame_for_state") or "")
    if selected:
        for path in source_frame_paths:
            if path == selected or path.endswith("/" + selected.rsplit("/", 1)[-1]):
                return [path]
    return list(source_frame_paths[-1:])


def _history(
    *, shot_idx: int, event: str, action: dict[str, Any],
    previous: dict[str, Any] | None, new: dict[str, Any] | None,
    source_frame_paths: list[str],
) -> MemoryHistoryRecord:
    return MemoryHistoryRecord(
        timestamp=datetime.now().isoformat(),
        shot_idx=shot_idx,
        event=event,
        prev_value=previous,
        new_value=new,
        reasoning=_reason(action),
        source_frames=_source_frames(action, source_frame_paths),
    )


def _base_state(entry: Any, action: dict[str, Any]) -> tuple[Any | None, str]:
    raw = action.get("target_state_idx")
    if raw is None:
        return None, "requires target_state_idx"
    try:
        index = int(raw)
    except (TypeError, ValueError):
        return None, f"invalid target_state_idx {raw!r}"
    state = next(
        (item for item in (entry.states or []) if int(item.state_idx) == index), None
    )
    return (state, "") if state is not None else (None, f"base state_idx {index} not found")


class TextOnlyAgenticMemoryManager(AgenticMemoryManager):
    """Production controller + registries with logical, asset-free state creation."""

    async def apply_rollout_writes(
        self,
        *,
        work_items: list[dict[str, Any]],
        kept_per_second: dict[int, list[str]],
        shot_idx: int,
        style: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Materialize validated writes in the candidate bank for the GRPO reward."""
        rejected = []
        executed = []
        for item in work_items:
            write = item["write"]
            final_action = item["final_action"]
            source_paths: list[str] = []
            for second in write["evidence_seconds"]:
                for path in kept_per_second.get(second, []) or []:
                    if path not in source_paths and os.path.exists(path):
                        source_paths.append(path)
            source_paths = sorted(source_paths, key=_source_frame_time_key)
            if not source_paths:
                rejected.append({
                    "index": item["index"],
                    "phase": "execution",
                    "reason": "no source frame resolved from evidence_seconds",
                    "write": copy.deepcopy(write),
                    "controller_resolution": copy.deepcopy(item["resolution"]),
                })
                continue

            old_target_ref_images = self._ref_images_for_verify(
                target_memory_type=final_action.get("memory_type", ""),
                target_id=final_action.get("target_id"),
                target_state_idx=final_action.get("target_state_idx"),
            )
            summary = await self._apply_action(
                final_action=final_action,
                source_frame_paths=source_paths,
                shot_idx=shot_idx,
                style=style,
            )
            if not summary.get("ok"):
                rejected.append({
                    "index": item["index"],
                    "phase": "execution",
                    "reason": (
                        f"handler-skipped: {summary.get('note') or 'ok=False'}"
                    ),
                    "write": copy.deepcopy(write),
                    "controller_resolution": copy.deepcopy(item["resolution"]),
                    "handler_result": summary,
                })
                continue

            executed.append({
                "index": item["index"],
                "write": copy.deepcopy(write),
                "controller_resolution": copy.deepcopy(item["resolution"]),
                "final_action": final_action,
                "result": summary,
                "source_frame_paths": source_paths[-6:],
                "old_target_ref_images": old_target_ref_images[:4],
            })

        return executed, rejected

    @staticmethod
    def _retriever_state_indices(entry: Any) -> set[int]:
        return {
            int(state.state_idx)
            for state in (getattr(entry, "states", None) or [])
            if getattr(state, "state_idx", None) is not None
        }

    async def _apply_action(
        self,
        final_action: dict[str, Any],
        source_frame_paths: list[str],
        shot_idx: int,
        style: str,
    ) -> dict[str, Any]:
        action = dict(final_action or {})
        action_type = str(action.get("action_type") or "NONE").upper()
        memory_type = str(action.get("memory_type") or "").lower()
        summary: dict[str, Any] = {
            "action_type": action_type,
            "memory_type": memory_type,
            "target_id": action.get("target_id"),
            "target_name": action.get("target_name"),
            "target_state_idx": action.get("target_state_idx"),
            "ok": False,
            "note": "",
            "materialization": "logical_text_only",
        }
        if action_type == "NONE":
            summary.update(ok=True, note="no-op")
            return summary
        try:
            if action_type == "DELETE":
                self._apply_delete(action, shot_idx, summary)
            elif memory_type == "character":
                await self._apply_character_text(action, source_frame_paths, shot_idx, summary)
            elif memory_type == "environment":
                await self._apply_environment_text(action, source_frame_paths, shot_idx, summary)
            elif memory_type == "noteworthy":
                await self._apply_noteworthy_text(action, source_frame_paths, shot_idx, summary)
            elif memory_type == "style":
                self._apply_style(action, source_frame_paths, shot_idx, summary)
            else:
                summary["note"] = f"unknown memory_type: {memory_type}"
        except Exception as exc:
            summary["note"] = f"error: {type(exc).__name__}: {exc}"
        return summary

    async def _new_name(self, action: dict[str, Any], prefix: str, shot_idx: int) -> tuple[str, str]:
        text = str(action.get("proposed_text") or "")
        raw = action.get("target_name") or (text[:60] if text else f"{prefix}_{shot_idx}")
        concise = await self._generate_concise_name(str(raw))
        return concise, sanitize_filename(concise)

    async def _apply_character_text(
        self, action: dict[str, Any], frames: list[str], shot_idx: int, summary: dict[str, Any]
    ) -> None:
        action_type = str(action["action_type"]).upper()
        target_id = action.get("target_id")
        if action_type == "ADD" and target_id is not None:
            summary["note"] = "ADD with target_id is invalid; existing entries must use UPDATE"
            return
        if action_type == "UPDATE":
            entry = find_entry(target_id, self.character_memory)
            if entry is None:
                summary["note"] = f"UPDATE target not found: {target_id}"
                return
            base, error = _base_state(entry, action)
            if base is None:
                summary["note"] = f"UPDATE: character {error}"
                return
            index = max((int(state.state_idx) for state in entry.states), default=-1) + 1
            text = str(action.get("proposed_text") or base.state_description)
            features = normalize_character_state_features(
                action.get("proposed_state_features"), full_dictionary_tracking=False
            )
            state = CharacterStateInfo(
                state_idx=index,
                state_label=str(action.get("state_label") or ""),
                state_description=text,
                original_state_description=text,
                state_features=features,
                original_state_features=dict(features),
                changed_keys=list(action.get("changed_keys") or []),
                changed_state_features_before=dict(action.get("changed_state_features_before") or {}),
                changed_state_features_after=dict(action.get("changed_state_features_after") or {}),
                portrait_paths={},
                version=0,
                created_at_shot=shot_idx,
                updated_at_shot=shot_idx,
            )
            if state.changed_keys and not state.changed_state_features_before:
                state.changed_state_features_before = {
                    key: (base.state_features or {}).get(key) for key in state.changed_keys
                }
            if state.changed_keys and not state.changed_state_features_after:
                state.changed_state_features_after = {
                    key: state.state_features.get(key) for key in state.changed_keys
                }
            entry.states.append(state)
            entry.updated_at_shot = shot_idx
            entry.history.append(_history(
                shot_idx=shot_idx, event="UPDATE", action=action,
                previous={"base_state_idx": int(base.state_idx)},
                new={"state_idx": index, "state_description": text,
                     "state_features": features, "changed_keys": state.changed_keys,
                     "changed_state_features_before": state.changed_state_features_before,
                     "changed_state_features_after": state.changed_state_features_after},
                source_frame_paths=frames,
            ))
            summary.update(ok=True, target_state_idx=index,
                           note=f"UPDATE appended state_{index} on character {target_id}")
            return
        if action_type == "ADD" and target_id is None:
            text = str(action.get("proposed_text") or "")
            name, safe = await self._new_name(action, "Character", shot_idx)
            features = normalize_character_state_features(
                action.get("proposed_state_features"), full_dictionary_tracking=False
            )
            state = CharacterStateInfo(
                state_idx=0, state_description=text, original_state_description=text,
                state_features=features, original_state_features=dict(features),
                portrait_paths={}, version=0, created_at_shot=shot_idx,
                updated_at_shot=shot_idx,
            )
            entry_id = f"character_{safe}"
            entry = CharacterMemoryEntry(
                entry_id=entry_id, character_idx=_next_available_memory_index(
                    self.character_memory, "character_idx"
                ), identifier=safe, name=name, status="active", version=0,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
                static_features=str(action.get("static_features") or text),
                state_description=text, portrait_paths={}, active_state_idx=0,
                states=[state], history=[],
            )
            entry.history.append(_history(
                shot_idx=shot_idx, event="ADD", action=action, previous=None,
                new={"entry_id": entry_id, "state_idx": 0,
                     "state_description": text, "state_features": features},
                source_frame_paths=frames,
            ))
            self.character_memory.append(entry)
            summary.update(ok=True, target_id=entry_id, target_state_idx=0,
                           note=f"ADD new character entity {entry_id} state_0")
            return
        summary["note"] = f"character {action_type} not supported"

    async def _apply_environment_text(
        self, action: dict[str, Any], frames: list[str], shot_idx: int, summary: dict[str, Any]
    ) -> None:
        action_type = str(action["action_type"]).upper()
        target_id = action.get("target_id")
        if action_type == "ADD" and target_id is not None:
            summary["note"] = "ADD with target_id is invalid; existing entries must use UPDATE"
            return
        if action_type == "UPDATE":
            entry = find_entry(target_id, self.environment_memory)
            if entry is None:
                summary["note"] = f"UPDATE target not found: {target_id}"
                return
            base, error = _base_state(entry, action)
            if base is None:
                summary["note"] = f"UPDATE: environment {error}"
                return
            index = max((int(state.state_idx) for state in entry.states), default=-1) + 1
            text = str(action.get("proposed_text") or base.state_description)
            state = EnvironmentStateInfo(
                state_idx=index, state_label=str(action.get("state_label") or ""),
                state_description=text, original_state_description=text,
                state_features={}, original_state_features={}, image_path=None,
                version=0, created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            entry.states.append(state)
            entry.updated_at_shot = shot_idx
            entry.history.append(_history(
                shot_idx=shot_idx, event="UPDATE", action=action,
                previous={"base_state_idx": int(base.state_idx)},
                new={"state_idx": index, "state_description": text,
                     "state_features": {}, "image_path": None},
                source_frame_paths=frames,
            ))
            summary.update(ok=True, target_state_idx=index,
                           note=f"UPDATE appended state_{index} on environment {target_id}")
            return
        if action_type == "ADD" and target_id is None:
            text = str(action.get("proposed_text") or "")
            name, safe = await self._new_name(action, "Environment", shot_idx)
            state = EnvironmentStateInfo(
                state_idx=0, state_description=text, original_state_description=text,
                state_features={}, original_state_features={}, image_path=None,
                version=0, created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            entry_id = f"environment_{safe}"
            entry = EnvironmentMemoryEntry(
                entry_id=entry_id, environment_idx=_next_available_memory_index(
                    self.environment_memory, "environment_idx"
                ), identifier=safe, name=name, status="active", version=0,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
                location_type=str(action.get("location_type") or ""),
                static_features=str(action.get("static_features") or text),
                state_description=text, image_path=None, active_state_idx=0,
                states=[state], history=[],
            )
            entry.history.append(_history(
                shot_idx=shot_idx, event="ADD", action=action, previous=None,
                new={"entry_id": entry_id, "state_idx": 0,
                     "state_description": text, "state_features": {}, "image_path": None},
                source_frame_paths=frames,
            ))
            self.environment_memory.append(entry)
            summary.update(ok=True, target_id=entry_id, target_state_idx=0,
                           note=f"ADD new environment entity {entry_id} state_0")
            return
        summary["note"] = f"environment {action_type} not supported"

    def _noteworthy_metadata(self, action: dict[str, Any], entry: Any | None = None) -> dict[str, Any]:
        if not bool(getattr(self, "enable_noteworthy_boundary_controls", False)):
            return {
                "attached_character": None,
                "is_worn": False,
                "mirrors_character_state_idx": None,
                "associated_environment": None,
                "scope_class": None,
            }
        return {
            "attached_character": _action_attached_character(action)
            or getattr(entry, "associated_character", None),
            "is_worn": _action_is_worn(action),
            "mirrors_character_state_idx": _action_mirrors_character_state_idx(action),
            "associated_environment": _action_associated_environment(action)
            or getattr(entry, "associated_environment", None),
            "scope_class": _action_scope_class(action),
        }

    async def _apply_noteworthy_text(
        self, action: dict[str, Any], frames: list[str], shot_idx: int, summary: dict[str, Any]
    ) -> None:
        action_type = str(action["action_type"]).upper()
        target_id = action.get("target_id")
        if action_type == "ADD" and target_id is not None:
            summary["note"] = "ADD with target_id is invalid; existing entries must use UPDATE"
            return
        if action_type == "UPDATE":
            entry = find_entry(target_id, self.noteworthy_memory)
            if entry is None:
                summary["note"] = f"UPDATE target not found: {target_id}"
                return
            placeholder = not (entry.states or []) and (
                bool(getattr(entry, "planned_future_only", False))
                or not bool(getattr(entry, "initial_state_is_available", True))
            )
            if not entry.states and not placeholder:
                summary["note"] = f"UPDATE: noteworthy {target_id} has no base states"
                return
            if placeholder:
                base = None
                index = 0
                event = "ADD"
                previous = {"planned_future_only": True}
                text = str(action.get("proposed_text") or action.get("target_name") or entry.name)
            else:
                base, error = _base_state(entry, action)
                if base is None:
                    summary["note"] = f"UPDATE: noteworthy {error}"
                    return
                index = max((int(state.state_idx) for state in entry.states), default=-1) + 1
                event = "UPDATE"
                previous = {"base_state_idx": int(base.state_idx),
                            "state_description": base.state_description,
                            "image_path": None}
                text = str(action.get("proposed_text") or base.state_description)
            metadata = self._noteworthy_metadata(action, entry)
            state = NoteworthyStateInfo(
                state_idx=index,
                state_label=str(
                    action.get("state_label")
                    or ("Initial observed state" if placeholder else "")
                ),
                state_description=text, original_state_description=text,
                state_features={}, original_state_features={}, image_path=None,
                version=0, created_at_shot=shot_idx, updated_at_shot=shot_idx,
                **metadata,
            )
            entry.states.append(state)
            entry.updated_at_shot = shot_idx
            if placeholder:
                entry.active_state_idx = 0
                entry.state_description = text
                entry.image_path = None
                entry.initial_state_is_available = True
                entry.planned_future_only = False
            elif (
                bool(getattr(self, "enable_noteworthy_boundary_controls", False))
                and not metadata["is_worn"]
                and metadata["mirrors_character_state_idx"] is None
            ):
                entry.active_state_idx = index
                entry.state_description = text
                entry.image_path = None
            if (
                bool(getattr(self, "enable_noteworthy_boundary_controls", False))
                and metadata["attached_character"]
                and not entry.associated_character
            ):
                entry.associated_character = metadata["attached_character"]
            if (
                bool(getattr(self, "enable_noteworthy_boundary_controls", False))
                and metadata["associated_environment"]
                and not entry.associated_environment
            ):
                entry.associated_environment = metadata["associated_environment"]
            entry.history.append(_history(
                shot_idx=shot_idx, event=event, action=action, previous=previous,
                new={"state_idx": index, "state_description": text,
                     "state_features": {}, "image_path": None, **metadata},
                source_frame_paths=frames,
            ))
            summary.update(ok=True, target_state_idx=index,
                           note=f"{event} appended noteworthy {target_id} state_{index}")
            return
        if action_type == "ADD" and target_id is None:
            text = str(action.get("proposed_text") or "")
            name, safe = await self._new_name(action, "Item", shot_idx)
            metadata = self._noteworthy_metadata(action)
            state = NoteworthyStateInfo(
                state_idx=0, state_label=text[:80], state_description=text,
                original_state_description=text, state_features={},
                original_state_features={}, image_path=None, version=0,
                created_at_shot=shot_idx, updated_at_shot=shot_idx, **metadata,
            )
            category = str(action.get("category") or "prop").lower()
            if category not in {"prop", "trace", "detail"}:
                category = "prop"
            entry_id = f"noteworthy_{safe}"
            entry = NoteworthyMemoryEntry(
                entry_id=entry_id, noteworthy_idx=_next_available_memory_index(
                    self.noteworthy_memory, "noteworthy_idx"
                ), identifier=name, name=name, status="active", version=0,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
                description=str(action.get("static_features") or text), category=category,
                associated_character=metadata["attached_character"],
                associated_environment=metadata["associated_environment"],
                states=[state], active_state_idx=0, image_path=None,
                state_description=text,
                narrative_significance=str(action.get("narrative_significance") or ""),
                history=[],
            )
            entry.history.append(_history(
                shot_idx=shot_idx, event="ADD", action=action, previous=None,
                new={"state_idx": 0, "state_description": text,
                     "state_features": {}, "image_path": None, **metadata},
                source_frame_paths=frames,
            ))
            self.noteworthy_memory.append(entry)
            summary.update(ok=True, target_id=entry_id, target_state_idx=0,
                           note=f"ADD new noteworthy entity {entry_id} state_0")
            return
        summary["note"] = f"noteworthy {action_type} not supported"
