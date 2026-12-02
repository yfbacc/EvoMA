from pydantic import BaseModel, Field
from typing import List, Optional, Union, Dict
from PIL import Image
from agentic_memory.state_feature_schema import state_feature_field_description

StateFeatureValue = Optional[Union[bool, str, List[str]]]



class EnvironmentInScene(BaseModel):
    idx: int = Field(
        description="The index of the environment in the scene, starting from 0",
    )
    identifier_in_scene: str = Field(
        description="A short, unique identifier for the environment in this specific scene",
        examples=["Modern Gym", "Beach Resort", "City Street at Night", "Coffee Shop"],
    )
    location_type: str = Field(
        description="The type of location: 'interior' for indoor scenes, 'exterior' for outdoor scenes, or 'mixed' for scenes that include both",
        examples=["interior", "exterior", "mixed"],
    )
    static_features: str = Field(
        description=(
            "The static, location-level features of the environment that remain constant "
            "throughout the scene, such as architecture, permanent fixtures, fixed "
            "furniture, room structure, and broad spatial layout. Exclude movable or "
            "holdable story props unless they are fixed set dressing. Focus on concrete, "
            "visualizable details."
        ),
        examples=[
            "A spacious modern gym with floor-to-ceiling glass walls, polished concrete floors, and rows of exercise equipment including weight racks and padded benches. High ceilings with exposed industrial beams and track lighting.",
            "A cozy coffee shop with exposed brick walls, wooden tables, a long marble counter with an espresso machine, pendant lights hanging from the ceiling, and large windows overlooking the street.",
        ]
    )
    state_description: str = Field(
        description=(
            "The dynamic visual features of this environment's initial state only "
            "(state_0). Describe location-level non-prop lighting, weather, time of day, "
            "color palette, mood, broad room/scene atmosphere, and initial "
            "location-level condition. Do not describe stable physical identity "
            "here; that belongs in static_features. "
            "Do not summarize later non-prop lighting changes, weather changes, damage, water, "
            "debris, cleanup, repair, or transformed conditions from the full script. "
            "Do not encode movable prop count, ownership, contents, position, glow, beam, "
            "cast color, reflections, or local illumination effects here."
        ),
        examples=[
            "Bright natural light flooding through the glass walls, creating a warm and energetic atmosphere. Sun-drenched with occasional lens flares. Vibrant, high-contrast colors.",
            "Warm yellow ambient lighting with soft shadows. Rainy evening outside with neon reflections on the wet windows. Cozy and intimate atmosphere with muted, warm tones.",
        ]
    )
    state_features: Dict[str, StateFeatureValue] = Field(
        default_factory=dict,
        description=state_feature_field_description("environment"),
    )

    def __str__(self):
        s = f"{self.identifier_in_scene} [{self.location_type}]\n"
        s += f"static features: {self.static_features}\n"
        s += f"state description: {self.state_description}\n"
        if self.state_features:
            s += f"state features: {self.state_features}\n"
        return s
