from pydantic import BaseModel, Field
from typing import List, Optional


class CharacterState(BaseModel):
    """Represents one visual state of a character throughout the story.

    State 0 is always the character's initial appearance. Subsequent states
    capture outfit changes, clothing damage, visible body condition,
    hairstyle changes, and wearable accessories. Independent held objects
    belong in noteworthy memory.
    """
    state_idx: int = Field(
        description="The index of this state, starting from 0 (initial appearance).",
        examples=[0, 1, 2],
    )
    state_label: str = Field(
        description="A brief human-readable label describing this state.",
        examples=[
            "Initial: red T-shirt",
            "Added blue jacket over red T-shirt",
            "Blue jacket with mud stains",
        ],
    )
    state_description: str = Field(
        description=(
            "A detailed description of the character state's visual features "
            "(clothing worn on the body, wearable accessories, hairstyle, "
            "visible damage/stains, injuries, etc.) in this state. "
            "Do not encode independent props that can be picked up, put down, "
            "opened, closed, broken, consumed, filled, or transferred. "
            "This replaces the character's base state_description for portrait "
            "generation."
        ),
        examples=[
            "Wearing a vibrant red moisture-wicking t-shirt, dark athletic shorts, and black-and-white soccer cleats.",
            "Wearing a crisp cobalt blue zip-up windbreaker jacket over a red t-shirt. The red collar is still visible at the neck. Dark athletic shorts and black-and-white soccer cleats.",
            "The cobalt blue windbreaker jacket is now heavily covered in dark mud spots and green grass streaks, especially along the sides and sleeves. Red t-shirt underneath. Dark athletic shorts and mud-covered black-and-white soccer cleats.",
        ],
    )
    trigger_description: Optional[str] = Field(
        default=None,
        description=(
            "A brief description of what triggers this state change. "
            "None for the initial state (state_idx == 0)."
        ),
        examples=[
            None,
            "Leo puts on a blue jacket from his sports bag due to a cool breeze.",
            "Leo slides across wet grass during a soccer match, getting mud and grass on his jacket.",
        ],
    )


class CharacterStates(BaseModel):
    """All visual states for a single character, extracted from the script."""
    character_identifier: str = Field(
        description="The character's identifier_in_scene.",
        examples=["Leo", "Alice"],
    )
    states: List[CharacterState] = Field(
        description=(
            "Ordered list of visual states. Index 0 is always the initial "
            "appearance. Each subsequent entry represents a visible change."
        ),
    )
