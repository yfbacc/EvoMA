from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class ShotBriefDescription(BaseModel):
    idx: int = Field(
        description="The index of the shot in the sequence, starting from 0.",
        examples=[0, 1, 2],
    )
    is_last: bool = Field(
        description=(
            "Whether this is the last shot. If True, the story of the script "
            "has ended and no more shots will be planned after this one."
        ),
        examples=[False, True],
    )

    cam_idx: Optional[int] = Field(
        default=None,
        description=(
            "Legacy camera index. The current agentic-memory I2V path does "
            "not plan or require this field."
        ),
        examples=[None, 0, 1, 2],
    )
    env_idx: Optional[int] = Field(
        default=None,
        description=(
            "The environment index used by this shot's first frame. This is "
            "planned by agentic memory before decomposition."
        ),
        examples=[None, 0, 1, 2],
    )
    visual_desc: str = Field(
        description=(
            "A vivid and detailed visual description of the shot that conveys "
            "rich visual information through text. Character identifiers in "
            "the description must match the character list and be enclosed in "
            "angle brackets, e.g. <Alice>, <Bob>. All visible characters "
            "should be described."
        ),
    )
    audio_desc: Optional[str] = Field(
        default="",
        description=(
            "A detailed description of the audio in the shot. Use an empty "
            "string if there is no audio."
        ),
    )
    duration_sec: int = Field(
        default=5,
        description=(
            "The intended generated video duration in seconds. Benchmark "
            "long-shot generation may set this to 10 or 15 for merged clips."
        ),
    )
    source_clip_indices: List[int] = Field(
        default_factory=list,
        description=(
            "Original benchmark clip indices represented by this generated "
            "shot. Empty for non-benchmark storyboard shots."
        ),
    )
    source_time_segments: List[str] = Field(
        default_factory=list,
        description=(
            "Original benchmark time ranges represented by this generated "
            "shot, such as ['0s-5s', '5s-10s']. These are time markers, not cuts."
        ),
    )
    long_shot_reason: Optional[str] = Field(
        default=None,
        description="Reason why adjacent benchmark clips were merged into one long shot.",
    )

    visible_character_idxs: List[int] = Field(
        default_factory=list,
        description=(
            "Indices of characters visible in this shot's first frame. This "
            "field can be planned by agentic memory before decomposition."
        ),
        examples=[[0], [1], [0, 1], []],
    )
    character_state_map: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "A mapping from visible character identifier to the visual-state "
            "index used for this shot's first frame."
        ),
    )
    env_state_map: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "A mapping from environment identifier to the location-level state "
            "index used for this shot's first frame."
        ),
    )
    noteworthy_state_map: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "A mapping from noteworthy entry name to the object/detail state "
            "index used for this shot's first frame."
        ),
    )
    noteworthy_idxs: List[int] = Field(
        default_factory=list,
        description=(
            "Indices of noteworthy entries that should be visible or referenced "
            "by this shot's first frame."
        ),
    )

    def __str__(self):
        return (
            f"Shot {self.idx}:\n"
            f"Camera Index: {self.cam_idx}\n"
            f"Environment Index: {self.env_idx}\n"
            f"Visual: {self.visual_desc}\n"
            f"Audio: {self.audio_desc or ''}"
        )


class ShotDescription(BaseModel):
    idx: int = Field(
        description="The index of the shot in the sequence, starting from 0."
    )
    is_last: bool = Field(
        description=(
            "Whether this is the last shot in the sequence. If True, no more "
            "shots will be planned after this one."
        )
    )

    cam_idx: Optional[int] = Field(
        default=None,
        description=(
            "Legacy camera index. The current agentic-memory I2V path does "
            "not plan or require this field."
        ),
        examples=[None, 0, 1, 2],
    )
    env_idx: Optional[int] = Field(
        default=None,
        description="The environment index used by this shot's first frame.",
        examples=[None, 0, 1, 2],
    )
    visual_desc: str = Field(
        description=(
            "A vivid and detailed visual description of the shot that conveys "
            "rich visual information through text. Character identifiers in "
            "the description must match the character list and be enclosed in "
            "angle brackets, e.g. <Alice>, <Bob>."
        ),
    )

    first_frame_desc: str = Field(
        description="The static first-frame image description for the I2V pipeline.",
    )
    visible_character_idxs: List[int] = Field(
        default_factory=list,
        description="Indices of characters visible in the first frame.",
        examples=[[0, 1], [0], []],
    )
    noteworthy_idxs: List[int] = Field(
        default_factory=list,
        description="Indices of noteworthy entries visible or relevant in the first frame.",
        examples=[[0, 2], [1], []],
    )
    motion_desc: str = Field(
        description=(
            "The video motion description after the first frame, including "
            "camera movement, character movement, object movement, lighting "
            "changes, and other temporal changes."
        ),
    )
    audio_desc: Optional[str] = Field(
        default="",
        description=(
            "A detailed description of the audio in the shot. Use an empty "
            "string if there is no audio."
        ),
    )
    duration_sec: int = Field(
        default=5,
        description=(
            "The intended generated video duration in seconds. Benchmark "
            "long-shot generation may set this to 10 or 15 for merged clips."
        ),
    )
    source_clip_indices: List[int] = Field(
        default_factory=list,
        description=(
            "Original benchmark clip indices represented by this generated "
            "shot. Empty for non-benchmark storyboard shots."
        ),
    )
    source_time_segments: List[str] = Field(
        default_factory=list,
        description=(
            "Original benchmark time ranges represented by this generated "
            "shot, such as ['0s-5s', '5s-10s']. These are time markers, not cuts."
        ),
    )
    long_shot_reason: Optional[str] = Field(
        default=None,
        description="Reason why adjacent benchmark clips were merged into one long shot.",
    )

    character_state_map: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "Character visual-state indices for this shot's first frame. This "
            "is the active state plan used by the I2V pipeline."
        ),
    )
    env_state_map: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "Environment state indices for this shot's first frame. Use these "
            "for room structure, fixed furniture, non-prop lighting, weather, "
            "time, location-level damage, and broad spatial arrangement. "
            "Movable or holdable prop light belongs to noteworthy_state_map "
            "with that prop."
        ),
    )
    noteworthy_state_map: Optional[Dict[str, int]] = Field(
        default=None,
        description=(
            "Noteworthy state indices for this shot's first frame, per entry name."
        ),
    )

    def __str__(self):
        return (
            f"Shot {self.idx}:\n"
            f"Camera Index: {self.cam_idx}\n"
            f"Environment Index: {self.env_idx}\n"
            f"Visual: {self.visual_desc}\n"
            f"First Frame: {self.first_frame_desc}\n"
            f"Motion: {self.motion_desc}\n"
            f"Audio: {self.audio_desc or ''}"
        )
