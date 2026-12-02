"""
Agentic Memory data structures.

Implements Section 2 of AGENTIC_MEMORY_PLAN.md:
- MemoryHistoryRecord (Section 4.6)
- MemoryEntry base (Section 2.1)
- CharacterMemoryEntry (Section 2.2)
- EnvironmentMemoryEntry (Section 2.3)
- StyleMemoryEntry (Section 2.4)
- NoteworthyMemoryEntry (Section 2.5)
- MemoryAction (Section 2.6)
- MemoryControllerResponse (Section 2.7)
- MemoryQueryResult (Section 5.2)
"""

from pydantic import BaseModel, Field, root_validator
from typing import Dict, List, Literal, Optional, Tuple, Union

StateFeatureValue = Optional[Union[bool, str, List[str]]]


def _join_field_name(*parts: str) -> str:
    return "_".join(parts)


_LEGACY_CHARACTER_STATE_FIELD = _join_field_name("dynamic", "features")
_LEGACY_CHARACTER_ORIGINAL_FIELD = _join_field_name("original", "dynamic", "features")
_LEGACY_ENVIRONMENT_STATE_FIELD = _join_field_name("atmosphere", "features")
_LEGACY_ENVIRONMENT_ORIGINAL_FIELD = _join_field_name("original", "atmosphere", "features")
_LEGACY_NOTEWORTHY_STATE_FIELD = _join_field_name("current", "state")


# ---------------------------------------------------------------------------
# Section 4.6 — History tracking
# ---------------------------------------------------------------------------

class MemoryHistoryRecord(BaseModel):
    """A single history record for a memory entry (Section 4.6)."""
    timestamp: str = Field(description="ISO-format timestamp")
    shot_idx: int = Field(description="Shot index when the event occurred")
    event: Literal["ADD", "UPDATE", "DELETE"] = Field(description="Operation type")
    prev_value: Optional[Dict] = Field(
        default=None,
        description="Previous state snapshot (UPDATE/DELETE)",
    )
    new_value: Optional[Dict] = Field(
        default=None,
        description="New state snapshot (ADD/UPDATE)",
    )
    reasoning: str = Field(default="", description="VLM reasoning for this action")
    source_frames: List[Union[str, int]] = Field(
        default_factory=list,
        description=(
            "Source frame paths that triggered or supported this action. "
            "Legacy registries may contain integer frame indices."
        ),
    )


# ---------------------------------------------------------------------------
# Section 2.1 — Base MemoryEntry
# ---------------------------------------------------------------------------

class MemoryEntry(BaseModel):
    """Common base fields shared by all four memory types (Section 2.1)."""
    entry_id: str = Field(description="Unique ID: {memory_type}_{name}")
    memory_type: Literal["character", "environment", "style", "noteworthy"]
    name: str = Field(description="Human-readable name")
    version: int = Field(default=0, description="Version counter; +1 on each UPDATE")
    status: Literal["active", "archived"] = Field(default="active")
    created_at_shot: int = Field(default=0)
    updated_at_shot: int = Field(default=0)
    description: str = Field(default="")
    history: List[MemoryHistoryRecord] = Field(default_factory=list)
    reasoning: str = Field(default="")


# ---------------------------------------------------------------------------
# Section 2.2 — Character Memory
# ---------------------------------------------------------------------------

class CharacterStateInfo(BaseModel):
    """A single visual state of a character.

    Character states describe the subject's own visible appearance: worn
    clothing, hairstyle, wearable accessories, clothing stains/damage, and
    visible body condition. Independent held objects belong in noteworthy
    memory, not character state.
    
    States are NOT ordered by time — a character can return to a previous state.
    Each state tracks its own version counter for description refinements.
    """
    state_idx: int = Field(description="Unique index of this state within the character")
    state_label: str = Field(default="", description="Short human-readable label")
    state_description: str = Field(
        default="",
        description=(
            "Full visual description for this character appearance state. "
            "Do not include independent props that can be picked up, put down, "
            "opened, closed, broken, consumed, filled, or transferred."
        ),
    )
    original_state_description: str = Field(
        default="",
        description="Original state_description at state creation, before any refinements",
    )
    state_features: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    original_state_features: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    changed_keys: List[str] = Field(default_factory=list)
    changed_state_features_before: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    changed_state_features_after: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    portrait_paths: Dict[str, str] = Field(
        default_factory=dict,
        description='{"front": "path", "side": "path", "back": "path"}',
    )
    version: int = Field(default=0, description="Refinement version within this state")
    trigger_description: Optional[str] = Field(default=None)
    created_at_shot: int = Field(default=0)
    updated_at_shot: int = Field(default=0)

    @root_validator(pre=True)
    def _migrate_legacy_fields(cls, data):
        if isinstance(data, dict):
            if "state_description" not in data and _LEGACY_CHARACTER_STATE_FIELD in data:
                data["state_description"] = data.get(_LEGACY_CHARACTER_STATE_FIELD) or ""
            if "original_state_description" not in data:
                data["original_state_description"] = (
                    data.get(_LEGACY_CHARACTER_ORIGINAL_FIELD)
                    or data.get("state_description")
                    or ""
                )
        return data


class CharacterMemoryEntry(MemoryEntry):
    """Character memory with multi-state tracking (Section 2.2).
    
    A character has multiple visual states (e.g. state_0: empty basket, 
    state_1: basket with flowers). Each state has its own version counter 
    for description refinements. The active_state_idx points to the 
    currently active state. States are NOT time-ordered — a character can 
    return to a previously seen state.
    """
    memory_type: Literal["character"] = "character"

    # Identity
    character_idx: int = Field(default=-1, description="Index in characters.json")
    identifier: str = Field(default="", description="identifier_in_scene")

    # Appearance — static features shared across all states
    static_features: str = Field(default="")

    # Multi-state tracking
    states: List[CharacterStateInfo] = Field(
        default_factory=list,
        description="All visual states for this character",
    )
    active_state_idx: int = Field(
        default=0,
        description="Index into states[] for the currently active state",
    )

    # Entry-level mirrors of active state
    state_description: str = Field(default="")
    portrait_paths: Dict[str, str] = Field(
        default_factory=dict,
        description='{"front": "path", "side": "path", "back": "path"}',
    )

    # Voice
    voice_id: Optional[str] = Field(default=None)
    voice_description: Optional[str] = Field(default=None)
    voice_sample_path: Optional[str] = Field(default=None)
    voice_created_at_shot: Optional[int] = Field(default=None)

    # Entry-level mirrors of the active state.
    state_label: str = Field(default="")
    trigger_description: Optional[str] = Field(default=None)

    @root_validator(pre=True)
    def _migrate_legacy_fields(cls, data):
        if isinstance(data, dict) and "state_description" not in data:
            data["state_description"] = data.get(_LEGACY_CHARACTER_STATE_FIELD) or ""
        return data


# ---------------------------------------------------------------------------
# Section 2.3 — Environment Memory
# ---------------------------------------------------------------------------

class EnvironmentStateInfo(BaseModel):
    """A single visual state of an environment (e.g. 'Night — rainy', 'Dawn — golden').

    States are NOT ordered by time — an environment can return to a previous state.
    Each state tracks its own version counter for description refinements.
    Environment states describe state-level dynamic location visual features
    through state_description: non-prop lighting, weather, time, atmosphere,
    location-level damage, repair, wetness, smoke, debris, cleanup, and broad
    spatial condition. Stable physical-location identity belongs in
    EnvironmentMemoryEntry.static_features. Movable or holdable props belong
    in noteworthy memory unless they have become fixed set dressing or caused
    visible location-level damage. Light emitted by a movable or holdable prop
    also belongs in noteworthy memory with that prop, including glow, beams,
    cast color, reflections, and local illumination effects.
    """
    state_idx: int = Field(description="Unique index of this state within the environment")
    state_label: str = Field(default="", description="Short human-readable label")
    state_description: str = Field(default="", description="Full atmosphere description for this state")
    original_state_description: str = Field(
        default="",
        description="Original state_description at state creation, before any refinements",
    )
    state_features: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    original_state_features: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    image_path: Optional[str] = Field(
        default=None,
        description="Path to the generated environment image for this state",
    )
    version: int = Field(default=0, description="Refinement version within this state")
    trigger_description: Optional[str] = Field(default=None)
    created_at_shot: int = Field(default=0)
    updated_at_shot: int = Field(default=0)

    @root_validator(pre=True)
    def _migrate_legacy_fields(cls, data):
        if isinstance(data, dict):
            if "state_description" not in data and _LEGACY_ENVIRONMENT_STATE_FIELD in data:
                data["state_description"] = data.get(_LEGACY_ENVIRONMENT_STATE_FIELD) or ""
            if "original_state_description" not in data:
                data["original_state_description"] = (
                    data.get(_LEGACY_ENVIRONMENT_ORIGINAL_FIELD)
                    or data.get("state_description")
                    or ""
                )
        return data


class EnvironmentMemoryEntry(MemoryEntry):
    """Environment memory with multi-state tracking (Section 2.3).

    An environment has multiple visual states (e.g. state_0: Night — rainy,
    state_1: Post-shattering, state_2: Late night — quiet, state_3: Dawn).
    Each state has its own version counter for description refinements.
    The active_state_idx points to the currently active state.
    States are NOT time-ordered — an environment can return to a
    previously seen state.
    Environment memory stores only location-level state. Movable or holdable story
    props and their emitted light should be represented as noteworthy memory,
    not as environment state.
    """
    memory_type: Literal["environment"] = "environment"

    environment_idx: int = Field(default=-1)
    identifier: str = Field(default="")
    location_type: str = Field(default="interior")

    static_features: str = Field(default="")

    # Multi-state tracking
    states: List[EnvironmentStateInfo] = Field(
        default_factory=list,
        description="All visual states for this environment",
    )
    active_state_idx: int = Field(
        default=0,
        description="Index into states[] for the currently active state",
    )

    # Entry-level mirrors of active state
    state_description: str = Field(default="")
    image_path: Optional[str] = Field(default=None)

    permanent_changes: List[str] = Field(default_factory=list)

    @root_validator(pre=True)
    def _migrate_legacy_fields(cls, data):
        if isinstance(data, dict) and "state_description" not in data:
            data["state_description"] = data.get(_LEGACY_ENVIRONMENT_STATE_FIELD) or ""
        return data


# ---------------------------------------------------------------------------
# Section 2.4 — Style Memory
# ---------------------------------------------------------------------------

class StyleMemoryEntry(MemoryEntry):
    """Text-only style memory with shot range bindings (Section 2.4)."""
    memory_type: Literal["style"] = "style"

    style_label: str = Field(default="")
    color_palette: str = Field(default="")
    lighting_convention: str = Field(default="")
    texture_style: str = Field(default="")

    active_shot_range: Optional[Tuple[int, int]] = Field(default=None)
    is_global: bool = Field(default=True)


# ---------------------------------------------------------------------------
# Section 2.5 — Noteworthy Memory
# ---------------------------------------------------------------------------

class NoteworthyStateInfo(BaseModel):
    """A single visual state of a noteworthy entity.

    Noteworthy states describe independent prop/object/local-detail state:
    contents, condition, ownership, location, or relation to a character. Worn
    clothing and character body-visible condition belong in character memory.
    Each state has its own version counter.
    """
    state_idx: int = Field(description="Unique index within the noteworthy entry")
    state_label: str = Field(default="")
    state_description: str = Field(
        default="",
        description=(
            "Textual description of this specific noteworthy state. state_0 is "
            "the initial visible state only; later persistent condition, "
            "contents, ownership, location, or relation changes are appended as "
            "new state_N entries by runtime UPDATE actions."
        ),
    )
    original_state_description: str = Field(default="")
    state_features: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    original_state_features: Dict[str, StateFeatureValue] = Field(default_factory=dict)
    attached_character: Optional[str] = Field(
        default=None,
        description=(
            "Character identifier when this noteworthy state is a worn or "
            "attached wearable mirror."
        ),
    )
    is_worn: bool = Field(
        default=False,
        description="True when this state is worn on or attached to a character.",
    )
    mirrors_character_state_idx: Optional[int] = Field(
        default=None,
        description=(
            "Character state_idx this worn noteworthy state mirrors. Used to "
            "keep attached wearable references synchronized with character memory."
        ),
    )
    associated_environment: Optional[str] = Field(
        default=None,
        description=(
            "Environment identifier when this noteworthy state is a local "
            "detail/trace tied to a specific location."
        ),
    )
    scope_class: Optional[str] = Field(
        default=None,
        description="Deterministic memory boundary class for this noteworthy state.",
    )
    image_path: Optional[str] = Field(default=None, description="Latest version image for this state")
    version: int = Field(default=0, description="Refinement version within this state")
    created_at_shot: int = Field(default=0)
    updated_at_shot: int = Field(default=0)

    @root_validator(pre=True)
    def _migrate_legacy_fields(cls, data):
        if isinstance(data, dict):
            if "state_description" not in data and _LEGACY_NOTEWORTHY_STATE_FIELD in data:
                data["state_description"] = data.get(_LEGACY_NOTEWORTHY_STATE_FIELD) or ""
            if "original_state_description" not in data:
                data["original_state_description"] = data.get("state_description") or ""
        return data


class NoteworthyMemoryEntry(MemoryEntry):
    """Noteworthy (prop / trace / detail) memory (Section 2.5)."""
    memory_type: Literal["noteworthy"] = "noteworthy"

    noteworthy_idx: int = Field(default=-1)
    identifier: str = Field(default="")
    category: Literal["prop", "trace", "detail"] = Field(default="prop")
    associated_character: Optional[str] = Field(default=None)
    associated_environment: Optional[str] = Field(default=None)

    # Multi-state representation. The flat fields below are kept only for
    # backward compat with older registry dumps; query and handlers always
    # use states[].
    states: List[NoteworthyStateInfo] = Field(default_factory=list)
    active_state_idx: int = Field(default=0)

    # Entry-level mirrors of the active state.
    image_path: Optional[str] = Field(default=None)
    narrative_significance: str = Field(default="")
    state_description: str = Field(default="")
    initial_state_is_available: bool = Field(default=True)
    planned_future_only: bool = Field(default=False)
    first_appearance_shot: Optional[int] = Field(default=None)
    planning_note: str = Field(default="")

    @root_validator(pre=True)
    def _migrate_legacy_fields(cls, data):
        if isinstance(data, dict) and "state_description" not in data:
            data["state_description"] = data.get(_LEGACY_NOTEWORTHY_STATE_FIELD) or ""
        return data


# ---------------------------------------------------------------------------
# Section 2.6 — MemoryAction (VLM output)
# ---------------------------------------------------------------------------

class MemoryAction(BaseModel):
    """A single memory operation produced by the VLM (Section 2.6)."""
    action_type: Literal["ADD", "UPDATE", "DELETE", "NONE"]
    memory_type: Literal["character", "environment", "style", "noteworthy"]
    target_id: Optional[str] = Field(
        default=None,
        description="entry_id for UPDATE/DELETE",
    )
    target_name: Optional[str] = Field(
        default=None,
        description="Name for ADD",
    )
    details: Dict = Field(default_factory=dict)
    source_frame_indices: List[int] = Field(default_factory=list)
    reasoning: str = Field(default="")
    old_memory: Optional[str] = Field(default=None, description="Previous text for UPDATE")


# ---------------------------------------------------------------------------
# Section 2.7 — MemoryControllerResponse
# ---------------------------------------------------------------------------

class MemoryControllerResponse(BaseModel):
    """Combined output of the two-phase VLM pipeline (Section 2.7)."""
    visual_facts: List[str] = Field(default_factory=list)
    actions: List[MemoryAction] = Field(default_factory=list)
    observation_log: str = Field(default="")
    timings: Dict[str, float] = Field(
        default_factory=dict,
        description="Per-stage wall-clock timings for this shot's memory pipeline",
    )


# ---------------------------------------------------------------------------
# Section 5.2 — MemoryQueryResult
# ---------------------------------------------------------------------------

class MemoryQueryResult(BaseModel):
    """Structured result of a memory query for frame generation."""
    character_refs: List[Tuple[str, str]] = Field(default_factory=list)
    environment_refs: List[Tuple[str, str]] = Field(default_factory=list)
    style_text: str = Field(default="")
    noteworthy_refs: List[Tuple[str, str]] = Field(default_factory=list)
