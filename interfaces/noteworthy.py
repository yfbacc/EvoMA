from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Union

from agentic_memory.state_feature_schema import state_feature_field_description

StateFeatureValue = Optional[Union[bool, str, List[str]]]


class NoteworthyInScene(BaseModel):
    """A narratively important independent prop, object, or local visual detail."""

    idx: int = Field(
        description="The index of the noteworthy entity in the scene, starting from 0.",
    )
    identifier_in_scene: str = Field(
        description="A short unique identifier for this prop, object, or local detail.",
        examples=["Red Ceramic Cup", "Torn Letter", "Silver Key"],
    )
    category: str = Field(
        default="prop",
        description="The type of noteworthy entity: prop, trace, or detail.",
    )
    static_features: str = Field(
        default="",
        description=(
            "Stable visual identity of the object/detail: shape, material, color, "
            "markings, size, and design. Do not include camera framing, motion, "
            "or character appearance while worn on the body."
        ),
    )
    state_description: str = Field(
        default="",
        description=(
            "The dynamic visual state for this noteworthy entity's current "
            "state. During initialization this is the initial visible state "
            "only: contents, condition, ownership, persistent location, and "
            "relation to a character when relevant. It must not summarize "
            "later script changes; runtime UPDATE actions append later states. "
            "The entity should be an independent object or detail, not "
            "clothing currently worn on a character."
        ),
    )
    state_features: Dict[str, StateFeatureValue] = Field(
        default_factory=dict,
        description=state_feature_field_description("noteworthy"),
    )
    narrative_significance: str = Field(
        default="",
        description="Why this object/detail may matter for future visual continuity.",
    )
    associated_character: Optional[str] = Field(
        default=None,
        description="Character identifier associated with this entity, if any.",
    )
    associated_environment: Optional[str] = Field(
        default=None,
        description="Environment identifier associated with this entity, if any.",
    )
    initial_state_is_available: bool = Field(
        default=True,
        description=(
            "Whether the entity has a usable visible state at the beginning of "
            "the video. Future-only entities should set this to false."
        ),
    )
    planned_future_only: bool = Field(
        default=False,
        description=(
            "True when the entity is planned by the script but should not get "
            "an initial visual state/reference until it first appears."
        ),
    )
    first_appearance_shot: Optional[int] = Field(
        default=None,
        description=(
            "First shot index where this entity is expected to visibly appear, "
            "when the script or planning text makes that clear."
        ),
    )
    planning_note: str = Field(
        default="",
        description=(
            "Optional note about the planned future appearance or state. This "
            "is text planning context, not a usable visual state."
        ),
    )

    def __str__(self):
        return (
            f"{self.identifier_in_scene} [{self.category}]\n"
            f"static features: {self.static_features}\n"
            f"state description: {self.state_description}\n"
            f"state features: {self.state_features}\n"
            f"significance: {self.narrative_significance}\n"
        )
