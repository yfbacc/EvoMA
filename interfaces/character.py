from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict
from PIL import Image
from agentic_memory.state_feature_schema import state_feature_field_description

StateFeatureValue = Optional[Union[bool, str, List[str]]]




class CharacterInScene(BaseModel):
    idx: int = Field(
        description="The index of the character in the scene, starting from 0",
    )
    identifier_in_scene: str = Field(
        description="The identifier for the character in this specific scene, which may differ from the base identifier",
        examples=["Alice", "Bob the Builder"],
    )
    is_visible: bool = Field(
        description="Indicates whether the character is visible in this scene",
        examples=[True, False],
    )
    static_features: str = Field(
        description="The static features of the character in this specific scene, such as facial features and body shape that remain constant or are rarely changed. If the character is not visible, this field can be left empty.",
        examples=[
            "Alice has long blonde hair and blue eyes, and is of slender build.",
            "Bob the Builder is a middle-aged man with a sturdy build.",
        ]
    )
    state_description: str = Field(
        description=(
            "The visual description for the character's current state. "
            "During initialization this is the initial visible state only: "
            "clothing worn on the body, wearable accessories, hairstyle if it "
            "may vary, and body-visible condition. Independent props held by "
            "the character belong to noteworthy memory, not this field."
        ),
        examples=[
            "Wearing a red scarf and a black leather jacket",
        ]
    )
    state_features: Dict[str, StateFeatureValue] = Field(
        default_factory=dict,
        description=state_feature_field_description("character"),
    )
    voice_description: Optional[str] = Field(
        default=None,
        description="A description of the character's voice traits (e.g. gender, age, tone, accent). Used for voice consistency across clips when voice conversion is enabled.",
        examples=[
            "Female, mid-20s, warm and cheerful tone, slight Southern accent",
            "Male, deep baritone, calm and authoritative",
        ]
    )
    voice_reference_audio: Optional[str] = Field(
        default=None,
        description="Path to the reference audio file for this character's voice. Used by Seed-VC to maintain consistent voice across clips. Set automatically after the first clip with dialogue is generated.",
    )

    def __str__(self):
        # Alice[visible]
        # static features: Alice has long blonde hair and blue eyes, and is of slender build.
        # state description: Wearing a red scarf and a black leather jacket

        s = f"{self.identifier_in_scene}"
        s += "[visible]" if self.is_visible else "[not visible]"
        s += "\n"
        s += f"static features: {self.static_features}\n"
        s += f"state description: {self.state_description}\n"
        if self.state_features:
            s += f"state features: {self.state_features}\n"

        return s



class CharacterInEvent(BaseModel):
    index: int = Field(
        description="The index of the character in the event, starting from 0",
    )
    identifier_in_event: str = Field(
        description="The unique identifier for the character in the event",
        examples=["Alice", "Bob the Builder"],
    )

    active_scenes: Dict[int, str] = Field(
        description="A dictionary mapping scene indices to their identifiers in specific scenes.",
        examples=[
            {0: "Alice", 2: "Alice in Wonderland", 5: "Alice"},
            {1: "Bob the Builder", 3: "Bob", 4: "Bob"},
        ]
    )

    static_features: str = Field(
        description="The static features of the character in the event, such as facial features and body shape that remain constant or are rarely changed.",
        examples=[
            "Alice has long blonde hair and blue eyes, and is of slender build. She often wears casual, comfortable clothing.",
            "Bob the Builder is a middle-aged man with a sturdy build. He typically wears a hard hat and work overalls.",
        ]
    )



class CharacterInNovel(BaseModel):
    index: int = Field(
        description="The index of the character in the novel, starting from 0",
    )
    identifier_in_novel: str = Field(
        description="The unique identifier for the character in the novel",
        examples=["Alice", "Bob the Builder"],
    )

    active_events: Dict[int, str] = Field(
        description="A dictionary mapping event indices to their identifiers in specific events.",
        examples=[
            {0: "Alice", 2: "Alice in Wonderland", 5: "Alice"},
            {1: "Bob the Builder", 3: "Bob", 4: "Bob"},
        ]
    )

    static_features: str = Field(
        description="The static features of the character in the novel, such as facial features and body shape that remain constant or are rarely changed.",
        examples=[
            "Alice has long blonde hair and blue eyes, and is of slender build. She often wears casual, comfortable clothing.",
            "Bob the Builder is a middle-aged man with a sturdy build. He typically wears a hard hat and work overalls.",
        ]
    )
