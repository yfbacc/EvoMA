from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt

from interfaces import NoteworthyInScene
from utils.retry import after_func


system_prompt_template_extract_noteworthy = """
[Role]
You are a top-tier movie script analysis expert specializing in prop and visual-continuity tracking.

[Task]
Analyze the provided script and extract the narratively important props, objects, and local visual details that may need persistent visual reference images across shots.

[Input]
You will receive a script enclosed within <SCRIPT> and </SCRIPT>.

[Output]
{format_instructions}

[Guidelines]
- Ensure that the language of all output values (not including keys) matches that used in the script.
- Extract only independent concrete visual entities that are already present in the opening shot or beginning state and may recur, move, change condition, change ownership, contain other objects, be picked up, put down, transferred, opened, closed, broken, consumed, filled, or need consistent depiction later.
- Good noteworthy entities include cups, keys, letters, weapons, food items, baskets, flowers, tools, bags, balls, removable or holdable light-emitting objects, removed objects, distinctive independent marks, spills, broken pieces, and other local details that the story may revisit.
- Do NOT extract characters. Characters belong in character memory.
- Do NOT extract character appearance states. Worn clothing, shoes worn on the body, hairstyle, body-visible condition, injuries, stains on worn clothing, mud on worn clothing, and other subject-appearance details belong in character memory.
- Do NOT extract a held object as part of the character. If a cup, key, ball, bag, weapon, letter, phone, or similar object matters while a character holds it, extract the object itself as noteworthy memory.
- Clothing belongs to noteworthy memory only when it is an independent object in the scene: folded on a chair, lying on the floor, inside a bag, removed and left behind, held separately before being worn, or otherwise treated as a separate prop. Clothing worn on the character belongs to character memory.
- Do NOT extract whole locations, fixed furniture, architecture, weather, or non-prop lighting. Those belong in environment memory. Light emitted by a movable or holdable prop belongs with that noteworthy prop, including its glow, beam, cast color, reflections, and local illumination effects.
- Do NOT extract style, palette, rendering texture, camera angle, shot composition, motion, or editing language. Those belong outside noteworthy memory.
- Do NOT extract background clutter unless it is narratively important or likely to recur.
- `static_features` should describe stable identity: shape, material, color, markings, design, and size.
- `state_description` should describe this entity's INITIAL visible state only. This is state_0 for noteworthy memory.
- `state_description` should describe the entity's visible contents, condition, ownership, persistent location, relation to a character, and any emitted prop light at the beginning of the video only.
- `state_description` MUST NOT summarize the whole script. MUST NOT include later damage, later stains, later wetness, later opened/closed condition, later filled/empty contents, later ownership transfer, later relocation, or any final transformed state that appears only later in the story. Later appearances are discovered by runtime UPDATE actions and become state_1, state_2, and so on.
- If the script describes multiple future states of the same prop/object/detail, extract only the stable identity in `static_features` and put only the opening visible state in `state_description`. Do not extract a future condition, content change, damage state, emitted effect, attachment, or transformed form as a separate entity.
- If a noteworthy entity first appears only after the opening shot, do not extract it during initialization. Runtime memory ADD will create it later if the rendered evidence and script context support it.
- If no meaningful opening-shot noteworthy entity exists, return an empty list.
"""


human_prompt_template_extract_noteworthy = \
"""
<SCRIPT>
{script}
</SCRIPT>
"""


class LegacyNoteworthyInSceneWithoutStateFeatures(BaseModel):
    idx: int = Field(
        description="The index of the noteworthy entity in the scene, starting from 0.",
    )
    identifier_in_scene: str = Field(
        description="A short unique identifier for this prop, object, or local detail.",
    )
    category: str = Field(
        default="prop",
        description="The type of noteworthy entity: prop, trace, or detail.",
    )
    static_features: str = Field(
        default="",
        description="Stable visual identity: shape, material, color, markings, design, and size.",
    )
    state_description: str = Field(
        default="",
        description=(
            "Initial visible state only for state_0. Do not summarize later "
            "script changes; runtime UPDATE actions append later states."
        ),
    )
    narrative_significance: str = Field(default="")
    associated_character: str | None = Field(default=None)
    associated_environment: str | None = Field(default=None)


class LegacyExtractNoteworthyWithoutStateFeaturesResponse(BaseModel):
    noteworthy: List[LegacyNoteworthyInSceneWithoutStateFeatures] = Field(
        default_factory=list,
        description="A list of narratively important props, objects, or local visual details.",
    )


_INTERACTIVE_INITIALIZATION_GUIDELINE = (
    "- The provided script is the currently available opening story context, "
    "not necessarily the full story. Extract only noteworthy entities visible "
    "or directly needed in this provided context. Do NOT infer future objects, "
    "future damage, future contents, future ownership, or future state changes "
    "beyond the provided script text.\n"
)


class NoteworthyExtractor:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    @retry(stop=stop_after_attempt(3), after=after_func)
    async def extract_noteworthy(
        self,
        script: str,
        interactive_benchmark_generation: bool = False,
    ) -> List[NoteworthyInScene]:
        parser = PydanticOutputParser(pydantic_object=LegacyExtractNoteworthyWithoutStateFeaturesResponse)
        system_prompt = system_prompt_template_extract_noteworthy
        if interactive_benchmark_generation:
            guideline = "- Ensure that the language of all output values (not including keys) matches that used in the script.\n"
            system_prompt = system_prompt.replace(guideline, guideline + _INTERACTIVE_INITIALIZATION_GUIDELINE)
        messages = [
            SystemMessage(content=system_prompt.format(
                format_instructions=parser.get_format_instructions(),
            )),
            HumanMessage(content=human_prompt_template_extract_noteworthy.format(script=script)),
        ]
        response = await (self.chat_model | parser).ainvoke(messages)
        return [NoteworthyInScene.model_validate(item.model_dump()) for item in response.noteworthy]
