from pydantic import BaseModel, Field
from typing import Optional


class EnvironmentState(BaseModel):
    """Represents one visual state of an environment throughout the story.

    State 0 is always the environment's initial atmosphere. Subsequent states
    capture location-level changes like time-of-day shifts, weather changes,
    non-prop lighting changes, broad spatial arrangement changes, or permanent
    structural damage. Movable or holdable prop changes belong in noteworthy
    memory unless they have become fixed set dressing or caused visible
    location-level damage. Light emitted by a movable or holdable prop also
    belongs in noteworthy memory with that prop, including glow, beams, cast
    color, reflections, and local illumination effects.
    """
    state_idx: int = Field(
        description="The index of this state, starting from 0 (initial atmosphere).",
        examples=[0, 1, 2],
    )
    state_label: str = Field(
        description="A brief human-readable label describing this state.",
        examples=[
            "Night — rainy, tense",
            "Post-mirror shattering — glass on floor",
            "Late night — quiet, cold",
            "Dawn — golden sunlight",
        ],
    )
    state_description: str = Field(
        description=(
            "A detailed description of the environment's location-level atmospheric "
            "features (non-prop lighting, weather, time of day, color palette, mood, broad "
            "spatial arrangement, and any non-temporary structural or location-level "
            "visual changes) in this state. This replaces the environment's base "
            "state_description for image generation. Do NOT encode count, contents, "
            "ownership, position, glow, beam, cast color, reflections, or local "
            "illumination effects of movable or holdable props here."
        ),
        examples=[
            "Dim, low ambient cool blue-grey lighting with rain hammering against the window. Deep shadows, cold palette, tense and feverish mood.",
            "Pale golden sunlight filtering through blinds in thin dusty beams, illuminating floating dust motes and broken glass on the floor. Warm, exhausted, raw atmosphere.",
        ],
    )
    trigger_description: Optional[str] = Field(
        default=None,
        description=(
            "A brief description of what event in the script causes the transition "
            "to this location-level state. None for state 0 (initial). A removable "
            "prop appearing, disappearing, moving, being held, turning on, glowing, "
            "or casting light is not by itself an environment-state trigger."
        ),
        examples=[
            None,
            "The mirror shatters, scattering glass across the floor",
            "Time passes to 3 AM, the storm calms to a drizzle",
            "Dawn breaks, sunlight begins filtering through the blinds",
        ],
    )
