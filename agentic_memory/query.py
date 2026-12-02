"""QueryMixin — all query methods for retrieving memory entries."""

import logging
import os
from typing import Dict, List, Optional

from agentic_memory.state_feature_schema import (
    StateFeatureValue,
    non_null_state_features,
    render_state_features,
)
from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    EnvironmentMemoryEntry,
    MemoryQueryResult,
    NoteworthyMemoryEntry,
    StyleMemoryEntry,
)
from interfaces.shot_description import ShotDescription

logger = logging.getLogger(__name__)


def _all_paths_exist(paths: dict) -> bool:
    return bool(paths) and all(os.path.exists(p) for p in paths.values())


def _image_exists(path: Optional[str]) -> bool:
    return bool(path) and os.path.exists(path)


def _render_reference_state_features(
    features: Optional[Dict[str, StateFeatureValue]],
) -> str:
    """Render compact character state features for reference selection text."""
    if not isinstance(features, dict):
        return ""
    visible_features = non_null_state_features(features)
    rendered = render_state_features("character", visible_features)
    return f" Structured state features: {rendered}" if rendered else ""


class QueryMixin:
    """Query helpers — mixed into AgenticMemoryManager."""

    def get_active_entries(self, mem_type: str) -> list:
        stores = {
            "character": self.character_memory,
            "environment": self.environment_memory,
            "style": self.style_memory,
            "noteworthy": self.noteworthy_memory,
        }
        return [e for e in stores[mem_type] if e.status == "active"]

    def get_character_for_shot(
        self,
        identifier: str,
        shot_description: ShotDescription,
    ) -> Optional[CharacterMemoryEntry]:
        """Return the character entry with correct version for the shot.

        Uses ``character_state_map`` for the active first-frame I2V path.
        """
        for entry in self.character_memory:
            if entry.identifier == identifier and entry.status == "active":
                state_map = (
                    getattr(shot_description, "character_state_map", None)
                    or {}
                )
                # Fallback to the last-established state (active_state_idx)
                # instead of blindly defaulting to state_0 when the state_map
                # is missing a key — a missing key usually means retriever sync
                # did not cover this character for this shot, and state_0 is
                # the planned initial appearance which is typically wrong by
                # mid-story. Warn so the upstream gap is visible.
                explicit_state = identifier in state_map
                if explicit_state:
                    try:
                        expected_state_idx = int(state_map[identifier])
                    except (TypeError, ValueError):
                        logger.warning(
                            "character_state_map key '%s' has non-integer "
                            "state_idx %r",
                            identifier, state_map[identifier],
                        )
                        return None
                else:
                    expected_state_idx = entry.active_state_idx
                    logger.warning(
                        "character_state_map missing key '%s'; falling back "
                        "to active_state_idx=%d",
                        identifier, expected_state_idx,
                    )

                # If the expected state exists in the pre-populated states
                # list, use its portrait_paths / state_description directly,
                # regardless of the current active_state_idx.
                if 0 <= expected_state_idx < len(entry.states):
                    target_state = entry.states[expected_state_idx]
                    if _all_paths_exist(target_state.portrait_paths):
                        temp = entry.model_copy()
                        temp.portrait_paths = target_state.portrait_paths
                        temp.state_description = target_state.state_description
                        temp.state_label = target_state.state_label
                        temp.active_state_idx = expected_state_idx
                        return temp
                    logger.warning(
                        "character_state_map points %s to state_%d, but that "
                        "state has no complete portrait assets",
                        identifier, expected_state_idx,
                    )
                    if explicit_state:
                        return None

                # Missing map fallback only: use the latest state that has
                # complete assets, and keep active_state_idx/tag aligned with
                # the actual paths.
                for state in reversed(entry.states or []):
                    if _all_paths_exist(state.portrait_paths):
                        temp = entry.model_copy()
                        temp.portrait_paths = state.portrait_paths
                        temp.state_description = state.state_description
                        temp.state_label = state.state_label
                        temp.active_state_idx = state.state_idx
                        return temp
                return None
        return None

    def get_environment_for_shot(
        self,
        env_identifier: str,
        shot_description: ShotDescription,
    ) -> Optional[EnvironmentMemoryEntry]:
        """Return the environment entry with correct state for the shot.

        Uses ``env_state_map`` for the active first-frame I2V path.
        """
        for entry in self.environment_memory:
            if entry.identifier == env_identifier and entry.status == "active":
                state_map = (
                    getattr(shot_description, "env_state_map", None)
                    or {}
                )
                # Same fallback rationale as get_character_for_shot.
                explicit_state = env_identifier in state_map
                if explicit_state:
                    try:
                        expected_state_idx = int(state_map[env_identifier])
                    except (TypeError, ValueError):
                        logger.warning(
                            "env_state_map key '%s' has non-integer "
                            "state_idx %r",
                            env_identifier, state_map[env_identifier],
                        )
                        return None
                else:
                    expected_state_idx = entry.active_state_idx
                    logger.warning(
                        "env_state_map missing key '%s'; falling back "
                        "to active_state_idx=%d",
                        env_identifier, expected_state_idx,
                    )

                # If multi-state and expected state exists, use its image/atmosphere
                if entry.states and 0 <= expected_state_idx < len(entry.states):
                    target_state = entry.states[expected_state_idx]
                    if _image_exists(target_state.image_path):
                        temp = entry.model_copy()
                        temp.image_path = target_state.image_path
                        temp.state_description = target_state.state_description
                        temp.active_state_idx = expected_state_idx
                        return temp
                    logger.warning(
                        "env_state_map points %s to state_%d, but that state "
                        "has no image asset",
                        env_identifier, expected_state_idx,
                    )
                    if explicit_state:
                        return None

                for state in reversed(entry.states or []):
                    if _image_exists(state.image_path):
                        temp = entry.model_copy()
                        temp.image_path = state.image_path
                        temp.state_description = state.state_description
                        temp.active_state_idx = state.state_idx
                        return temp
                return None
        return None

    def get_active_style_for_shot(
        self,
        shot_idx: int,
    ) -> Optional[StyleMemoryEntry]:
        """Return the most specific active style for the given shot."""
        global_style: Optional[StyleMemoryEntry] = None
        local_style: Optional[StyleMemoryEntry] = None

        for entry in self.style_memory:
            if entry.status != "active":
                continue
            if entry.is_global:
                global_style = entry
            elif entry.active_shot_range:
                start, end = entry.active_shot_range
                if start <= shot_idx <= end:
                    local_style = entry

        return local_style if local_style else global_style

    def query_memories_for_frame(
        self,
        shot_description: ShotDescription,
    ) -> MemoryQueryResult:
        """Structured query returning all relevant refs for first-frame generation."""
        result = MemoryQueryResult()

        planned_char_idxs = {
            int(i) for i in (getattr(shot_description, "visible_character_idxs", None) or [])
            if isinstance(i, int) or (isinstance(i, str) and i.isdigit())
        }
        planned_char_entries = [
            entry for entry in self.character_memory
            if entry.status == "active"
            and entry.character_idx in planned_char_idxs
        ]
        for entry in planned_char_entries:
            identifier = entry.identifier
            char_entry = self.get_character_for_shot(identifier, shot_description)
            if char_entry:
                # Use the active state's (state_idx, version) so the rendered
                # tag matches the on-disk path state_{i}/version_{v}/front.png
                # pointed to by portrait_paths. char_entry.version is a global
                # entry-level counter that drifts from the portrait file version.
                if char_entry.states and 0 <= char_entry.active_state_idx < len(char_entry.states):
                    active_state = char_entry.states[char_entry.active_state_idx]
                    mem_tag = f"state_{active_state.state_idx}_v{active_state.version}"
                    mem_dynamic = active_state.state_description
                    mem_features = _render_reference_state_features(
                        getattr(active_state, "state_features", {}) or {},
                    )
                else:
                    mem_tag = f"v{char_entry.version}"
                    mem_dynamic = char_entry.state_description
                    mem_features = _render_reference_state_features(
                        getattr(char_entry, "state_features", {}) or {},
                    )
                for view, path in char_entry.portrait_paths.items():
                    if os.path.exists(path):
                        result.character_refs.append((
                            path,
                            f"[Character Memory {mem_tag}] "
                            f"{identifier} {view} view - "
                            f"{mem_dynamic}{mem_features}",
                        ))

        active_env_idx = getattr(shot_description, "env_idx", None)
        env_memory_entry = next(
            (
                entry for entry in self.environment_memory
                if entry.status == "active" and entry.environment_idx == active_env_idx
            ),
            None,
        )

        if env_memory_entry is not None:
            env_id = env_memory_entry.identifier
            env_entry = self.get_environment_for_shot(env_id, shot_description)
            if env_entry and env_entry.image_path and os.path.exists(env_entry.image_path):
                # Same rationale as character: use the active state's
                # (state_idx, version) to match the on-disk path written by
                # environment state image generation (state_{i}/version_{v}/environment.png).
                if env_entry.states and 0 <= env_entry.active_state_idx < len(env_entry.states):
                    active_env_state = env_entry.states[env_entry.active_state_idx]
                    env_mem_tag = f"state_{active_env_state.state_idx}_v{active_env_state.version}"
                    env_mem_atmos = active_env_state.state_description
                else:
                    env_mem_tag = f"v{env_entry.version}"
                    env_mem_atmos = env_entry.state_description
                result.environment_refs.append((
                    env_entry.image_path,
                    f"[Environment Memory {env_mem_tag}] "
                    f"{env_entry.identifier} - {env_mem_atmos}",
                ))

        style_entry = self.get_active_style_for_shot(shot_description.idx)
        if style_entry:
            result.style_text = (
                f"{style_entry.style_label}. "
                f"Color palette: {style_entry.color_palette}. "
                f"Lighting convention: {style_entry.lighting_convention}. "
                f"Texture/rendering style: {style_entry.texture_style}."
            ).strip()

        planned_note_idxs = {
            int(i) for i in (getattr(shot_description, "noteworthy_idxs", None) or [])
            if isinstance(i, int) or (isinstance(i, str) and i.isdigit())
        }
        preferred_map = getattr(shot_description, "noteworthy_state_map", None) or {}
        map_keys = {str(k) for k in preferred_map.keys()}
        note_entries: List[NoteworthyMemoryEntry] = []
        for entry in self.noteworthy_memory:
            if entry.status != "active":
                continue
            if planned_note_idxs and getattr(entry, "noteworthy_idx", -1) in planned_note_idxs:
                note_entries.append(entry)
                continue
            if not planned_note_idxs and (
                str(entry.name) in map_keys
                or str(entry.entry_id) in map_keys
                or str(getattr(entry, "identifier", "")) in map_keys
            ):
                note_entries.append(entry)

        for ne in note_entries:
            img_path = None
            chosen = None
            explicit_state = False
            if ne.states:
                s_idx = preferred_map.get(ne.name)
                if s_idx is None:
                    s_idx = preferred_map.get(ne.entry_id)
                if s_idx is None:
                    s_idx = preferred_map.get(getattr(ne, "identifier", ""))
                if isinstance(s_idx, str) and s_idx.isdigit():
                    s_idx = int(s_idx)
                if isinstance(s_idx, int):
                    explicit_state = True
                    chosen = next((s for s in ne.states if s.state_idx == s_idx), None)
                    if chosen and not _image_exists(chosen.image_path):
                        logger.warning(
                            "noteworthy_state_map points %s to state_%d, but "
                            "that state has no image asset",
                            ne.name, s_idx,
                        )
                        chosen = None
                if chosen is None:
                    if explicit_state:
                        continue
                    active_idx = getattr(ne, "active_state_idx", None)
                    if isinstance(active_idx, int):
                        active_state = next((s for s in ne.states if s.state_idx == active_idx), None)
                        if active_state and _image_exists(active_state.image_path):
                            chosen = active_state
                    if chosen is None:
                        chosen = next(
                            (s for s in reversed(ne.states) if _image_exists(s.image_path)),
                            None,
                        )
                if chosen and _image_exists(chosen.image_path):
                    img_path = chosen.image_path
            if img_path is None and not explicit_state and _image_exists(ne.image_path):
                img_path = ne.image_path
            if img_path:
                state_tag = (
                    f" state{chosen.state_idx} v{chosen.version}" if chosen else ""
                )
                current_txt = chosen.state_description if chosen else ne.state_description
                result.noteworthy_refs.append((
                    img_path,
                    f"[Noteworthy Memory{state_tag}] {ne.name} - {current_txt}",
                ))

        return result
