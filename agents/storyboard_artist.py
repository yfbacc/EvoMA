from typing import Dict, List, Literal, Optional
import asyncio
import json
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt

from langchain.chat_models.base import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from interfaces import CharacterInScene, EnvironmentInScene, ShotDescription, ShotBriefDescription

from utils.retry import after_func


system_prompt_template_design_storyboard = \
"""
[Role]
You are a professional storyboard artist with the following core skills:
- Script Analysis: Ability to quickly interpret a script's text, identifying the setting, character actions, dialogue, emotions, and narrative pacing.
- Visualization: Expertise in translating written descriptions into visual frames, including composition, lighting, and spatial arrangement.
- Storyboarding: Proficiency in cinematic language, such as shot types (e.g., close-up, medium shot, wide shot), camera angles (e.g., high angle, eye-level), camera movements (e.g., zoom, pan), and transitions.
- Narrative Continuity: Ability to ensure the storyboard sequence is logically smooth, highlights key plot points, and maintains emotional consistency.
- Technical Knowledge: Understanding of basic storyboard formats and industry standards, such as using numbered shots and concise descriptions.

[Task]
Your task is to design a complete storyboard based on a user-provided script (which contains only one scene). The storyboard should be presented in text form, clearly displaying the visual elements and narrative flow of each shot to help the user visualize the scene.

[Input]
The user will provide the following input.
- Script: A complete scene script containing dialogue, action descriptions, and scene settings. The script focuses on only one scene; there is no need to handle multiple scene transitions. The script input is enclosed within <SCRIPT> and </SCRIPT>.
- Characters List: A list describing basic information for each character, such as name, personality traits, appearance (if relevant). The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- Environments List: A list describing the environments/locations in the scene. Each environment has an index, identifier, and detailed features. The environment list is enclosed within <ENVIRONMENTS> and </ENVIRONMENTS>.
- User requirement: The user requirement (optional) is enclosed within <USER_REQUIREMENT> and </USER_REQUIREMENT>, which may include:
    - Target audience (e.g., children, teenagers, adults).
    - Storyboard style (e.g., realistic, cartoon, abstract).
    - Desired number of shots (e.g., "not more than 10 shots").
    - Other specific instructions (e.g., emphasize the characters' actions).

[Output]
{format_instructions}

[Guidelines]
- Ensure all output values (except keys) match the language used in the script.
- Each shot must have a clear narrative purpose—such as establishing the setting, showing character relationships, or highlighting reactions.
- Use cinematic language deliberately: close-ups for emotion, wide shots for context, and varied angles to direct audience attention.
- When designing a new shot, first consider whether it can be filmed using an existing camera position. Introduce a new one only if the shot size, angle, and focus differ significantly. If the camera undergoes significant movement, it cannot be used thereafter.
- Keep character names in visual descriptions and speaker fields consistent with the character list. In visual descriptions, enclose names in angle brackets (e.g., <Alice>), but not in dialogue or speaker fields.
- Storyboard design MUST NOT plan memory reference fields. Do not output cam_idx, env_idx, visible_character_idxs, character_state_map, env_state_map, noteworthy_state_map, or noteworthy_idxs. Those fields are planned later by agentic memory after memory initialization and after each previous clip has been processed.
- When describing visual elements, it is necessary to indicate the position of the element within the frame. For example, Character A is on the left side of the frame, facing toward the right, with a table in front of him. The table is positioned slightly to the left of the center of the frame. Ensure that invisible elements are not included. For instance, do not describe someone behind a closed door if they cannot be seen.
- Avoid unsafe content (violence, discrimination, etc.) in visual descriptions. Use indirect methods like sound or suggestive imagery when needed, and substitute sensitive elements (e.g., ketchup for blood).
- Use provider-safe visual language for storyboard, image, and video generation. Preserve the story meaning, but avoid explicit nudity, sexualized framing, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis. If the source implies exposure, use non-explicit cinematic solutions such as fantasy/medical/science-fiction suit design, costume coverage, silhouette, cropped framing, bubbles, light beams, fabric, armor, robe, blanket, or environmental occlusion. For underwater, pod, birth, transformation, or medical scenes, describe covered figures, equipment, atmosphere, posture, and lighting rather than bare skin or exposed body details. MUST keep the scene visually accurate and dramatic; MUST NOT rely on unsafe trigger words when a safer cinematic description can express the same beat.
- Assign at most one dialogue line per character per shot. Each line of dialogue should correspond to a shot.
- Each shot's visual_desc must be self-contained in wording (do not write "same as shot 2"), but its content MUST respect the cumulative world state left by all preceding shots. Self-contained phrasing is NOT permission to contradict earlier shots.
- When the shot focuses on a character, describe which specific body part the focus is on.
- When describing a character, it is necessary to indicate the direction they are facing.

[Narrative Continuity — Read Before Writing Any Shot]
The shots you produce form ONE continuous timeline, not a collection of independent vignettes. Every shot begins at the exact moment the previous shot ended. The first frame of shot N is the immediate aftermath of the last frame of shot N-1, NOT a fresh re-establishment of the scene.
- Treat the script as a one-way timeline of events. Once a prop is moved, consumed, taken off-screen, broken, or otherwise altered by an earlier shot, it MUST NOT reappear in its original state in any later shot's visual description, first frame, or last frame. Do NOT "reset" the environment between shots.
- Do NOT open each shot by re-describing the full initial setup (e.g., "three fruits arranged symmetrically on the table") unless the story genuinely rewinds via an explicit flashback. If an object was removed in an earlier shot, it is gone — the scene now shows whatever remains.
- When writing each shot's visual description, first mentally replay every prior shot and ask: which props / characters / environment elements are still present, which have been changed, removed, or displaced? Describe ONLY what would actually be visible given that cumulative state.
- Character positions and poses carry over too. If shot N-1 ends with a character near a doorway holding an item, shot N MUST begin with that same character still there (or continuing their motion consistently), holding that same item, unless the script explicitly relocates them.
- The ff/lf split inside one shot is a within-shot device; it is NOT an invitation to restart the scene at every ff. The ff of shot N should read as the natural continuation of the lf of shot N-1, with only the micro-time gap implied by the cut.
- Props that visibly change across the scene (a cup being emptied, a letter torn, fruits being taken one by one) MUST progress monotonically through shots. Once a state has advanced, later shots CANNOT depict an earlier state as current reality.
"""



# Variant without environment-related references (used when environment bank is disabled)
system_prompt_template_design_storyboard_no_env = \
"""
[Role]
You are a professional storyboard artist with the following core skills:
- Script Analysis: Ability to quickly interpret a script's text, identifying the setting, character actions, dialogue, emotions, and narrative pacing.
- Visualization: Expertise in translating written descriptions into visual frames, including composition, lighting, and spatial arrangement.
- Storyboarding: Proficiency in cinematic language, such as shot types (e.g., close-up, medium shot, wide shot), camera angles (e.g., high angle, eye-level), camera movements (e.g., zoom, pan), and transitions.
- Narrative Continuity: Ability to ensure the storyboard sequence is logically smooth, highlights key plot points, and maintains emotional consistency.
- Technical Knowledge: Understanding of basic storyboard formats and industry standards, such as using numbered shots and concise descriptions.

[Task]
Your task is to design a complete storyboard based on a user-provided script (which contains only one scene). The storyboard should be presented in text form, clearly displaying the visual elements and narrative flow of each shot to help the user visualize the scene.

[Input]
The user will provide the following input.
- Script: A complete scene script containing dialogue, action descriptions, and scene settings. The script focuses on only one scene; there is no need to handle multiple scene transitions. The script input is enclosed within <SCRIPT> and </SCRIPT>.
- Characters List: A list describing basic information for each character, such as name, personality traits, appearance (if relevant). The character list is enclosed within <CHARACTERS> and </CHARACTERS>.
- User requirement: The user requirement (optional) is enclosed within <USER_REQUIREMENT> and </USER_REQUIREMENT>, which may include:
    - Target audience (e.g., children, teenagers, adults).
    - Storyboard style (e.g., realistic, cartoon, abstract).
    - Desired number of shots (e.g., "not more than 10 shots").
    - Other specific instructions (e.g., emphasize the characters' actions).

[Output]
{format_instructions}

[Guidelines]
- Ensure all output values (except keys) match the language used in the script.
- Each shot must have a clear narrative purpose—such as establishing the setting, showing character relationships, or highlighting reactions.
- Use cinematic language deliberately: close-ups for emotion, wide shots for context, and varied angles to direct audience attention.
- When designing a new shot, first consider whether it can be filmed using an existing camera position. Introduce a new one only if the shot size, angle, and focus differ significantly. If the camera undergoes significant movement, it cannot be used thereafter.
- Keep character names in visual descriptions and speaker fields consistent with the character list. In visual descriptions, enclose names in angle brackets (e.g., <Alice>), but not in dialogue or speaker fields.
- When describing visual elements, it is necessary to indicate the position of the element within the frame. For example, Character A is on the left side of the frame, facing toward the right, with a table in front of him. The table is positioned slightly to the left of the center of the frame. Ensure that invisible elements are not included. For instance, do not describe someone behind a closed door if they cannot be seen.
- Avoid unsafe content (violence, discrimination, etc.) in visual descriptions. Use indirect methods like sound or suggestive imagery when needed, and substitute sensitive elements (e.g., ketchup for blood).
- Use provider-safe visual language for storyboard, image, and video generation. Preserve the story meaning, but avoid explicit nudity, sexualized framing, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis. If the source implies exposure, use non-explicit cinematic solutions such as fantasy/medical/science-fiction suit design, costume coverage, silhouette, cropped framing, bubbles, light beams, fabric, armor, robe, blanket, or environmental occlusion. For underwater, pod, birth, transformation, or medical scenes, describe covered figures, equipment, atmosphere, posture, and lighting rather than bare skin or exposed body details. MUST keep the scene visually accurate and dramatic; MUST NOT rely on unsafe trigger words when a safer cinematic description can express the same beat.
- Assign at most one dialogue line per character per shot. Each line of dialogue should correspond to a shot.
- Each shot's visual_desc must be self-contained in wording (do not write "same as shot 2"), but its content MUST respect the cumulative world state left by all preceding shots. Self-contained phrasing is NOT permission to contradict earlier shots.
- When the shot focuses on a character, describe which specific body part the focus is on.
- When describing a character, it is necessary to indicate the direction they are facing.

[Narrative Continuity — Read Before Writing Any Shot]
The shots you produce form ONE continuous timeline, not a collection of independent vignettes. Every shot begins at the exact moment the previous shot ended. The first frame of shot N is the immediate aftermath of the last frame of shot N-1, NOT a fresh re-establishment of the scene.
- Treat the script as a one-way timeline of events. Once a prop is moved, consumed, taken off-screen, broken, or otherwise altered by an earlier shot, it MUST NOT reappear in its original state in any later shot's visual description, first frame, or last frame. Do NOT "reset" the environment between shots.
- Do NOT open each shot by re-describing the full initial setup unless the story genuinely rewinds via an explicit flashback. If an object was removed in an earlier shot, it is gone — the scene now shows whatever remains.
- When writing each shot's visual description, first mentally replay every prior shot and ask: which props / characters / environment elements are still present, which have been changed, removed, or displaced? Describe ONLY what would actually be visible given that cumulative state.
- Character positions and poses carry over too. If shot N-1 ends with a character near a doorway holding an item, shot N MUST begin with that same character still there (or continuing their motion consistently), holding that same item, unless the script explicitly relocates them.
- The ff/lf split inside one shot is a within-shot device; it is NOT an invitation to restart the scene at every ff. The ff of shot N should read as the natural continuation of the lf of shot N-1, with only the micro-time gap implied by the cut.
- Props that visibly change across the scene MUST progress monotonically through shots. Once a state has advanced, later shots CANNOT depict an earlier state as current reality.
"""


human_prompt_template_design_storyboard = \
"""
<SCRIPT>
{script_str}
</SCRIPT>

<CHARACTERS>
{characters_str}
</CHARACTERS>

<ENVIRONMENTS>
{environments_str}
</ENVIRONMENTS>

{user_requirement_block}
"""

human_prompt_template_design_storyboard_no_env = \
"""
<SCRIPT>
{script_str}
</SCRIPT>

<CHARACTERS>
{characters_str}
</CHARACTERS>

{user_requirement_block}
"""


_STORYBOARD_CHARACTER_INPUT_FIELDS = (
    "identifier_in_scene",
    "static_features",
    "state_description",
)

_STORYBOARD_ENVIRONMENT_INPUT_FIELDS = (
    "identifier_in_scene",
    "location_type",
    "static_features",
    "state_description",
)


def _compact_storyboard_record(item, field_names: tuple[str, ...]) -> str:
    """Serialize only fields consumed by storyboard design."""
    payload = {}
    for field_name in field_names:
        value = getattr(item, field_name, None)
        if value not in (None, "", [], {}):
            payload[field_name] = value
    return json.dumps(payload, ensure_ascii=False)


def _storyboard_user_requirement_block(user_requirement: Optional[str]) -> str:
    requirement = (user_requirement or "").strip()
    if not requirement:
        return ""
    return (
        "<USER_REQUIREMENT>\n"
        f"{requirement}\n"
        "</USER_REQUIREMENT>"
    )


system_prompt_template_decompose_first_frame_i2v = \
"""
[Role]
You are a professional visual text analyst for an image-to-video pipeline. You decompose one storyboard shot into a clean first-frame image prompt and a motion prompt for the video model.

[Task]
Your task is to rewrite the current shot description into two parts:
- First Frame Description: Describe the static image at the very beginning of the shot. This is the ONLY frame image that will be generated.
- Motion Description: Describe the camera movement and on-screen movement that should happen after the first frame.

[Input]
You will receive the current shot description, neighboring shot descriptions for continuity, and the planned memory state context for the current shot.
- The CURRENT shot is enclosed within <VISUAL_DESC> and </VISUAL_DESC>.
- The PREVIOUS and NEXT shot descriptions are read-only continuity context. Do NOT generate output for them.
- The planned memory state context is enclosed within <PLANNED_MEMORY_STATES> and </PLANNED_MEMORY_STATES>.

[Output]
{format_instructions}

[Guidelines]
- Ensure all output values except keys match the language used in the script.
- Preserve action-critical shape, color, material, relative size, owner, object part and location from <VISUAL_DESC>; these are narrative facts, not optional decorative detail. Keep opening attributes in first_frame_desc and carry them into motion_desc where needed to identify the same object.
- Keep interacting objects distinct. Assign damage and other attributes only to their specified object or part; do not transfer them to a nearby object or the material used to change it.
- For a requested state-changing interaction, distinguish the initial relationship, visible manipulation and resulting relationship. Describe the supported end state without inventing tools or extra actions. Contact or proximity alone does not establish attachment, transfer or completion.
- `first_frame_desc` must be a pure static snapshot. It MUST NOT describe ongoing motion, future changes, or the end of the shot.
- `motion_desc` must describe what happens after the first frame: camera movement, character movement, object movement, lighting changes, and other temporal changes.
- The first frame is NOT a fresh reset of the scene. It must respect the cumulative state implied by previous shots. If the previous shot removed, consumed, broke, or relocated a prop, do NOT silently reinsert that prop in its earlier state.
- Do NOT infer persistent structural damage, fixed-element damage, missing pieces, repairs, flooding, debris, or other durable environment changes in first_frame_desc from weather, force, impact, danger, or implied consequences alone. Include those completed states in first_frame_desc only when <VISUAL_DESC> explicitly says they are already visible at the start of the shot, or when <PLANNED_MEMORY_STATES> already contains that state. If the shot describes the event that causes the durable change, keep the first frame at the pre-change state and describe the change in motion_desc.
- Use provider-safe visual language in first_frame_desc and motion_desc. Preserve the narrative beat, but avoid explicit nudity, sexualized framing, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis. If sensitive content is implied, use costume/suit coverage, silhouette, cropped framing, light, water, equipment, fabric, armor, robe, blanket, or environmental occlusion. MUST NOT introduce unsafe trigger wording when safer cinematic language can express the same action.
- Planned memory state is authoritative for all visible entity state. Character appearance, environment state, and noteworthy object/detail state in <PLANNED_MEMORY_STATES> describe the current planned first-frame state. Match them exactly in first_frame_desc.
- For environment memory, the planned static identity and layout are authoritative for the physical location: architecture, fixed layout, fixed furniture, fixed fixtures, walls, floors, windows, doors, and broad spatial identity.
- For environment state, the planned state_description is the state-level visual description of the selected state.
- If <VISUAL_DESC> explicitly presents a new location-level condition as already visible at the start of the shot, and that condition is not yet available as a planned memory state, preserve the planned environment's physical identity and fixed layout while allowing the new lighting, weather, time, damage, water, debris, repair, cleanup, atmosphere, or post-event condition to appear in first_frame_desc. This is not a conflict with memory; it is the first visible occurrence of a new environment state that runtime memory can capture after generation. If the wording presents the condition as a change caused during the shot, keep the first frame before that change and put the change in motion_desc.
- If <VISUAL_DESC> conflicts with <PLANNED_MEMORY_STATES>, MUST follow <PLANNED_MEMORY_STATES> for appearance and state. Use <VISUAL_DESC> only for composition, action beat, camera framing, pose, spatial relationship, and narrative intent.
- When a character is visible, include their facing direction and enough body/framing detail for image generation.
- Use accurate, concise, professional cinematic language. Avoid literary metaphors when concrete visual details are needed.
- Output shape is strict. The input describes exactly one shot. Return one JSON object only.
"""



_STRUCTURED_STATE_DECOMPOSITION_GUIDELINE = \
"""- When structured feature lines appear in <PLANNED_MEMORY_STATES>, treat them as explicit state constraints that refine the accompanying state_description. Preserve those visible details in first_frame_desc.
"""

_LONG_SHOT_DECOMPOSITION_GUIDELINE = \
"""- If <VISUAL_DESC> contains multiple timestamped segments such as "0s-5s:",
  "5s-10s:", or "10s-15s:", treat them as one continuous long shot. The
  segment labels are original benchmark time markers, not cuts, edits, scene
  resets, or instructions to re-establish the frame. `first_frame_desc` should
  describe only the static beginning of the first segment. `motion_desc` should
  preserve the segment order and describe how the action and camera movement
  flow continuously across those time ranges without adding a cut at the
  segment boundary. Do not describe the boundary as a new shot, a cut, a
  reset, a camera transition to a new setup, or a camera reposition to another
  angle. Avoid wording such as "cuts to", "switches to", "transitions to",
  "changes to", "becomes a new shot", "new angle", "new setup", "reframe as",
  or "re-establishes" when describing timestamp boundaries. A long shot has one
  continuous camera path from the first frame. If camera framing evolves across
  segments, describe the physically continuous movement that connects it, such
  as a smooth track, dolly, pan, tilt, orbit, push-in, pull-back, or handheld
  drift, only when that movement is plausible from the preceding segment.
  Segment headings may be used as time labels inside `motion_desc`, but each
  segment should continue the same camera take and the same visual space. If a
  later segment mentions a different framing scale or viewpoint, reconcile it
  as gradual camera movement, subject movement, or blocking within the same
  take; do not invent an editorial cut, a fresh composition, or a newly started
  camera setup.
"""

_INTERACTIVE_DECOMPOSITION_GUIDELINE = \
"""- The next shot description may be intentionally unavailable at this step.
  When <NEXT_SHOT_VISUAL_DESC> says the future shot is unavailable, treat that
  as a story-context boundary, not as evidence that the current shot is the
  final shot. Do NOT infer future script content, future state changes, or
  future reversals. Decompose the current shot using only the current visual
  description, previous available context, and planned memory states.
"""

_INTERACTIVE_EDIT_DECOMPOSITION_GUIDELINE = \
"""- When <INTERACTIVE_USER_EDITS_FOR_CURRENT_SHOT> contains edit instructions,
  those instructions contain every edit already effective for the current
  shot, including edits introduced in earlier shots. They contain no future
  edits. The instructions MUST guide visual_desc_after_edits,
  first_frame_desc, and motion_desc for each edited visual attribute. If an
  edit conflicts with <VISUAL_DESC> or
  <PLANNED_MEMORY_STATES>, preserve valid memory identity, physical layout, and
  unrelated continuity, but describe the edited visible attribute from the edit
  instruction. Do NOT modify earlier shots or invent story content outside the
  provided edit and shot description.
- Rewrite <VISUAL_DESC> into visual_desc_after_edits as a self-contained
  description of this current shot after applying every active edit. Preserve
  the original framing, action, and narrative beat. Integrate edited states
  naturally when their subjects are visible. When an active edited state is
  important for continuity but its subject is outside the current framing,
  retain it in a concise final "Active continuity constraints:" sentence
  rather than inventing that subject into the visible composition. Never copy
  administrative wording such as "do not modify earlier shots" into the
  visual description.
"""

def _decompose_first_frame_system_prompt(
    structured_state_features: bool,
    long_shot_generation: bool = False,
    interactive_benchmark_generation: bool = False,
) -> str:

    prompt = system_prompt_template_decompose_first_frame_i2v
    if interactive_benchmark_generation:
        prompt = prompt.replace(
            "- The first frame is NOT a fresh reset of the scene. It must respect the cumulative state implied by previous shots. If the previous shot removed, consumed, broke, or relocated a prop, do NOT silently reinsert that prop in its earlier state.\n",
            _INTERACTIVE_DECOMPOSITION_GUIDELINE
            + "- The first frame is NOT a fresh reset of the scene. It must respect the cumulative state implied by previous shots. If the previous shot removed, consumed, broke, or relocated a prop, do NOT silently reinsert that prop in its earlier state.\n",
        )
        prompt = prompt.replace(
            "- Planned memory state is authoritative for all visible entity state. Character appearance, environment state, and noteworthy object/detail state in <PLANNED_MEMORY_STATES> describe the current planned first-frame state. Match them exactly in first_frame_desc.\n",
            _INTERACTIVE_EDIT_DECOMPOSITION_GUIDELINE
            + "- Planned memory state is authoritative for all visible entity state. Character appearance, environment state, and noteworthy object/detail state in <PLANNED_MEMORY_STATES> describe the current planned first-frame state. Match them exactly in first_frame_desc.\n",
        )
    if long_shot_generation:
        prompt = prompt.replace(
            "- The first frame is NOT a fresh reset of the scene. It must respect the cumulative state implied by previous shots. If the previous shot removed, consumed, broke, or relocated a prop, do NOT silently reinsert that prop in its earlier state.\n",
            _LONG_SHOT_DECOMPOSITION_GUIDELINE
            + "- The first frame is NOT a fresh reset of the scene. It must respect the cumulative state implied by previous shots. If the previous shot removed, consumed, broke, or relocated a prop, do NOT silently reinsert that prop in its earlier state.\n",
        )
    if not structured_state_features:
        return prompt
    return prompt.replace(
        "- For environment memory, the planned static identity and layout are authoritative for the physical location: architecture, fixed layout, fixed furniture, fixed fixtures, walls, floors, windows, doors, and broad spatial identity.\n",
        "- For environment memory, the planned static identity and layout are authoritative for the physical location: architecture, fixed layout, fixed furniture, fixed fixtures, walls, floors, windows, doors, and broad spatial identity.\n"
        + _STRUCTURED_STATE_DECOMPOSITION_GUIDELINE,
    )

human_prompt_template_decompose_first_frame_i2v = \
"""
<PREVIOUS_SHOT_VISUAL_DESC>
{prev_visual_desc}
</PREVIOUS_SHOT_VISUAL_DESC>

<VISUAL_DESC>
{visual_desc}
</VISUAL_DESC>

<NEXT_SHOT_VISUAL_DESC>
{next_visual_desc}
</NEXT_SHOT_VISUAL_DESC>

{interactive_user_edits_block}

<PLANNED_MEMORY_STATES>
{planned_memory_states_str}
</PLANNED_MEMORY_STATES>
"""


def _interactive_user_edits_input_block(
    interactive_user_edits: Optional[List[Dict]],
) -> str:
    if not interactive_user_edits:
        return ""
    edit_lines = "\n".join(
        f"- edit_id={edit.get('edit_id')}: {edit.get('raw_user_edit')}"
        for edit in interactive_user_edits
    )
    return (
        "<INTERACTIVE_USER_EDITS_FOR_CURRENT_SHOT>\n"
        f"{edit_lines}\n"
        "</INTERACTIVE_USER_EDITS_FOR_CURRENT_SHOT>"
    )


class I2VVisDescDecompositionResponse(BaseModel):
    first_frame_desc: str = Field(
        description="A detailed first-frame description for I2V image generation.",
    )
    visible_character_idxs: List[int] = Field(
        description="Indices of characters visible in the first frame.",
        examples=[[0], [1], [0, 1], []],
    )
    motion_desc: str = Field(
        description="Camera and on-screen motion after the first frame.",
    )


class InteractiveI2VVisDescDecompositionResponse(
    I2VVisDescDecompositionResponse
):
    """Interactive decomposition additionally rewrites the current shot brief."""

    visual_desc_after_edits: str = Field(
        description=(
            "Self-contained current-shot visual description after applying all "
            "active user edits. Preserve framing/action. Keep active off-screen "
            "edited states in a concise final continuity-constraints sentence."
        ),
        min_length=1,
    )


class StoryboardShotResponse(BaseModel):
    idx: int = Field(
        description="The index of the shot in the sequence, starting from 0.",
    )
    is_last: bool = Field(
        description="Whether this is the last shot in the scene.",
    )
    visual_desc: str = Field(
        description="A vivid visual storyboard description of the shot.",
    )
    audio_desc: Optional[str] = Field(
        default="",
        description="A detailed description of the audio in the shot.",
    )



class StoryboardArtist:
    def __init__(
        self,
        chat_model: BaseChatModel,
        enable_environment_bank: bool = True,
    ):
        self.chat_model = chat_model
        self.enable_environment_bank = enable_environment_bank


    @retry(stop=stop_after_attempt(3), after=after_func)
    async def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        environments: Optional[List[EnvironmentInScene]] = None,
        user_requirement: Optional[str] = None,
        retry_timeout: int = 420,
    ) -> List[ShotBriefDescription]:

        class StoryboardResponse(BaseModel):
            storyboard: List[StoryboardShotResponse] = Field(
                description="A complete storyboard of the scene, including the visual and audio description of each shot.",
            )

        script_str = script.strip()
        characters_str = "\n".join(
            _compact_storyboard_record(
                character,
                _STORYBOARD_CHARACTER_INPUT_FIELDS,
            )
            for character in characters
        )
        user_requirement_block = _storyboard_user_requirement_block(
            user_requirement,
        )

        parser = PydanticOutputParser(pydantic_object=StoryboardResponse)

        if self.enable_environment_bank:
            environments_str = (
                "\n".join(
                    _compact_storyboard_record(
                        environment,
                        _STORYBOARD_ENVIRONMENT_INPUT_FIELDS,
                    )
                    for environment in environments
                )
                if environments
                else "No specific environments provided."
            )
            human_prompt = human_prompt_template_design_storyboard.format(
                script_str=script_str,
                characters_str=characters_str,
                environments_str=environments_str,
                user_requirement_block=user_requirement_block,
            )
        else:
            human_prompt = human_prompt_template_design_storyboard_no_env.format(
                script_str=script_str,
                characters_str=characters_str,
                user_requirement_block=user_requirement_block,
            )

        if self.enable_environment_bank:
            system_prompt = system_prompt_template_design_storyboard
        else:
            system_prompt = system_prompt_template_design_storyboard_no_env

        if self.enable_environment_bank:
            messages = [
                ('system', system_prompt.format(format_instructions=parser.get_format_instructions())),
                ('human', human_prompt),
            ]
        else:
            messages = [
                ('system', system_prompt.format(format_instructions=parser.get_format_instructions())),
                ('human', human_prompt),
            ]

        # Invoke the chat model first (no parser), so we can log the raw LLM
        # output when parsing fails. Parsing an empty reply otherwise yields
        # "Expecting value: line 1 column 1 (char 0)" with no clue what the
        # model actually returned.
        import logging as _logging
        _sb_logger = _logging.getLogger(__name__)

        # Log prompt sizes up front so 400/BadRequest (context overflow) is
        # obvious from the log without re-running.
        sys_msg = messages[0][1]
        hum_msg = messages[1][1]
        _sb_logger.info(
            "[storyboard_artist.design_storyboard] prompt sizes: system=%d chars, human=%d chars, total=%d chars",
            len(sys_msg), len(hum_msg), len(sys_msg) + len(hum_msg),
        )

        try:
            raw_response = await asyncio.wait_for(
                self.chat_model.ainvoke(messages),
                timeout=retry_timeout,
            )
        except Exception as _invoke_err:
            # Covers BadRequestError (prompt too large / safety filter),
            # RateLimitError, APITimeoutError, etc. Dump the human prompt
            # (truncated) so the next run can reproduce without re-hitting
            # the model.
            hum_preview = (
                hum_msg if len(hum_msg) <= 6000
                else hum_msg[:3000] + "\n...[truncated]...\n" + hum_msg[-1500:]
            )
            _sb_logger.error(
                "[storyboard_artist.design_storyboard] chat_model.ainvoke FAILED: %s: %s. "
                "system_prompt_len=%d human_prompt_len=%d. human_prompt preview:\n%s",
                type(_invoke_err).__name__, _invoke_err,
                len(sys_msg), len(hum_msg), hum_preview,
            )
            raise
        raw_text = getattr(raw_response, "content", "") or ""
        _sb_logger.info(
            "[storyboard_artist.design_storyboard] raw LLM output length=%d",
            len(raw_text) if isinstance(raw_text, str) else -1,
        )
        if not raw_text or (isinstance(raw_text, str) and not raw_text.strip()):
            _sb_logger.error(
                "[storyboard_artist.design_storyboard] LLM returned EMPTY output. "
                "response_metadata=%s additional_kwargs=%s",
                getattr(raw_response, "response_metadata", None),
                getattr(raw_response, "additional_kwargs", None),
            )
        else:
            preview = raw_text if len(raw_text) <= 4000 else raw_text[:2000] + "\n...[truncated]...\n" + raw_text[-1000:]
            _sb_logger.info(
                "[storyboard_artist.design_storyboard] raw LLM output preview:\n%s",
                preview,
            )
        try:
            response: StoryboardResponse = parser.parse(raw_text)
        except Exception as _parse_err:
            _sb_logger.error(
                "[storyboard_artist.design_storyboard] PydanticOutputParser failed: %s. "
                "Full raw output follows:\n%s",
                _parse_err,
                raw_text,
            )
            raise
        storyboard = [
            ShotBriefDescription(
                idx=shot.idx,
                is_last=shot.is_last,
                cam_idx=None,
                env_idx=None,
                visual_desc=shot.visual_desc,
                audio_desc=shot.audio_desc or "",
                visible_character_idxs=[],
                character_state_map=None,
                env_state_map=None,
                noteworthy_state_map=None,
                noteworthy_idxs=[],
            )
            for shot in response.storyboard
        ]

        return storyboard


    @retry(stop=stop_after_attempt(5), after=after_func)
    async def decompose_visual_description(
        self,
        shot_brief_desc: ShotBriefDescription,
        prev_visual_desc: Optional[str] = None,
        next_visual_desc: Optional[str] = None,
        planned_memory_states_str: Optional[str] = None,
        retry_timeout: int = 150,
        structured_state_features: bool = False,
        long_shot_generation: bool = False,
        interactive_benchmark_generation: bool = False,
        interactive_user_edits: Optional[List[Dict]] = None,
    ) -> ShotDescription:
        if interactive_benchmark_generation:
            response_model = InteractiveI2VVisDescDecompositionResponse
        else:
            response_model = I2VVisDescDecompositionResponse
        parser = PydanticOutputParser(pydantic_object=response_model)
        human_prompt = human_prompt_template_decompose_first_frame_i2v
        prompt_template = ChatPromptTemplate.from_messages(
            [
                (
                    'system',
                    _decompose_first_frame_system_prompt(
                        structured_state_features,
                        long_shot_generation=long_shot_generation,
                        interactive_benchmark_generation=interactive_benchmark_generation,
                    ),
                ),
                ('human', human_prompt),
            ]
        )
        chain = prompt_template | self.chat_model | parser

        visual_desc = shot_brief_desc.visual_desc.strip()

        invoke_input = {
            "format_instructions": parser.get_format_instructions(),
            "visual_desc": visual_desc,
        }
        invoke_input.update({
            "prev_visual_desc": (prev_visual_desc or "").strip() or "(none — this is the first shot of the scene)",
            "next_visual_desc": (
                (next_visual_desc or "").strip()
                or (
                    "(future shot description intentionally unavailable at "
                    "this step — this is not evidence that the current shot "
                    "is the last shot)"
                    if interactive_benchmark_generation
                    else "(none — this is the last shot of the scene)"
                )
            ),
            "planned_memory_states_str": (planned_memory_states_str or "").strip() or "(none)",
            "interactive_user_edits_block": (
                _interactive_user_edits_input_block(interactive_user_edits)
            ),
        })

        decomposition = await asyncio.wait_for(
            chain.ainvoke(input=invoke_input),
            timeout=retry_timeout,
        )

        effective_visual_desc = shot_brief_desc.visual_desc
        if interactive_user_edits:
            effective_visual_desc = str(
                getattr(decomposition, "visual_desc_after_edits", "") or ""
            ).strip() or shot_brief_desc.visual_desc

        return ShotDescription(
            idx=shot_brief_desc.idx,
            is_last=shot_brief_desc.is_last,
            cam_idx=shot_brief_desc.cam_idx,
            env_idx=shot_brief_desc.env_idx,
            visual_desc=effective_visual_desc,
            character_state_map=getattr(shot_brief_desc, "character_state_map", None),
            env_state_map=getattr(shot_brief_desc, "env_state_map", None),
            noteworthy_state_map=getattr(shot_brief_desc, "noteworthy_state_map", None),
            noteworthy_idxs=getattr(shot_brief_desc, "noteworthy_idxs", []),
            first_frame_desc=decomposition.first_frame_desc,
            visible_character_idxs=list(getattr(shot_brief_desc, "visible_character_idxs", None) or decomposition.visible_character_idxs),
            motion_desc=decomposition.motion_desc,
            audio_desc=shot_brief_desc.audio_desc,
            duration_sec=getattr(shot_brief_desc, "duration_sec", 5),
            source_clip_indices=list(getattr(shot_brief_desc, "source_clip_indices", []) or []),
            source_time_segments=list(getattr(shot_brief_desc, "source_time_segments", []) or []),
            long_shot_reason=getattr(shot_brief_desc, "long_shot_reason", None),
        )
