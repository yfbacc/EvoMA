import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.chat_models.base import BaseChatModel
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import List
from tenacity import retry, stop_after_attempt
from interfaces import EnvironmentInScene
from langchain_core.messages import HumanMessage, SystemMessage

from agentic_memory.state_feature_schema import render_allowed_state_keys_prompt
from utils.retry import after_func


system_prompt_template_extract_environments = \
"""
[Role]
You are a top-tier movie script analysis expert specializing in production design and environment analysis.

[Task]
Your task is to analyze the provided script and extract all relevant environment/location information. Each distinct physical location mentioned in the script should be identified once and described in detail.

[Input]
You will receive a script enclosed within <SCRIPT> and </SCRIPT>.

Below is a simple example of the input:

<SCRIPT>
INT. MODERN GYM - DAY
A young woman performs hip thrusts on a padded bench. The gym features floor-to-ceiling glass walls revealing a turquoise beach outside.

EXT. BEACH - CONTINUOUS
The same woman walks along the sandy shore, palm trees swaying in the breeze.

INT. COFFEE SHOP - NIGHT
She sits alone at a corner table, rain streaking the windows. The warm glow of pendant lights illuminates her tired face.
</SCRIPT>

[Output]
{format_instructions}


[Guidelines]
- Ensure that the language of all output values (not including keys) matches that used in the script.
- Treat environment identity as physical-location identity. If the same room, corridor, exterior area, vehicle interior, stage, road, landscape, or other set appears multiple times with the same stable architecture, layout, fixed fixtures, or spatial identity, it MUST be extracted as one environment.
- Different visual conditions of the same physical location are environment states, not separate environments. This includes changes in time of day, non-prop lighting, weather, atmosphere, cleanliness, wetness, damage, repair, debris, flooding, smoke, fixed firelight, seasonal condition, or post-event condition.
- A same physical location may be extracted as a separate environment only in the rare case where the stable static features have changed so completely that the original architecture, layout, fixed fixtures, and spatial identity are no longer visually recognizable, while the script or physical continuity still makes clear that it is the same place. Use this exception only for a near-total transformation of the set's static identity, not for ordinary damage, cleanup, repair, weather, non-prop lighting, or atmosphere changes.
- Focus on VISUAL details that can be rendered in an image: architectural elements, furniture, objects, materials, colors, and non-prop lighting.
- Do NOT include any characters, their actions, or dialogue in the environment descriptions.
- The identifier should be concise but descriptive. It MUST name the stable physical place only. It MUST NOT include state labels such as the time, weather, damage condition, emotional phase, or final transformed condition.
- Static features should describe location-level permanent or fixed elements: architecture, walls, floors, windows, doors, built-in structures, fixed furniture, fixed fixtures, room structure, and broad spatial layout.
- state_description describes the state-level visual features of one specific environment state, not the stable identity of the environment.
- state_description should describe this environment's INITIAL visible state only. This is state_0 for environment memory. It should describe location-level transient elements: non-prop lighting, weather, time of day, mood, color palette, broad room/scene atmosphere, and the initial location-level condition.
- state_features should provide a complete structured dictionary for that same INITIAL visible state_0. Include every environment state key listed in the output schema. Use *_details keys for concise visible text details and boolean keys for clear true/false visual questions. Use null when a key is unknown, not visually decidable, or not applicable. Do not write English values in all caps for emphasis.
__STRUCTURED_STATE_KEY_LIBRARY__
- state_description MUST NOT summarize later visual states from the full script. MUST NOT include later non-prop lighting changes, weather changes, damage, water, debris, cleanup, repair, transformed conditions, or other future location-level state changes. Later visible conditions are discovered by runtime UPDATE actions and become state_1, state_2, and so on.
- Movable or holdable props are NOT environment state. Do NOT make removable objects part of the environment identity unless they are fixed set dressing. Examples that should NOT define environment state: basket, bouquet, fruit arrangement, cup, phone, key, letter, weapon, hand-held object, food being consumed.
- Light emitted by a movable or holdable prop is also NOT environment state. Do NOT put a prop's glow, beam, cast color, reflections, or local illumination effects into environment static_features or state_description. If that prop matters across shots, the prop and its emitted light belong in noteworthy memory.
- If a movable prop is important across shots, it should be described in the shot text as a prop, but the environment description should remain focused on the location itself.
- Be specific and concrete in descriptions—avoid abstract terms. Use visualizable details like "exposed brick walls" instead of "rustic atmosphere".
- If the script mentions a location but provides minimal description, infer reasonable details based on the context to make the environment complete and vivid.
"""


human_prompt_template_extract_environments = \
"""
<SCRIPT>
{script}
</SCRIPT>
"""


class ExtractEnvironmentsResponse(BaseModel):
    environments: List[EnvironmentInScene] = Field(
        ..., description="A list of environments extracted from the script."
    )


class EnvironmentInSceneWithoutStateFeatures(BaseModel):
    idx: int = Field(
        description="The index of the environment in the scene, starting from 0",
    )
    identifier_in_scene: str = Field(
        description="A short, unique identifier for the environment in this specific scene",
    )
    location_type: str = Field(
        description="The type of location: interior, exterior, or mixed.",
    )
    static_features: str = Field(
        description="Location-level permanent or fixed visual elements.",
    )
    state_description: str = Field(
        description=(
            "The state-level visual features of this environment's initial "
            "visible state only."
        ),
    )


class ExtractEnvironmentsWithoutStateFeaturesResponse(BaseModel):
    environments: List[EnvironmentInSceneWithoutStateFeatures] = Field(
        ..., description="A list of environments extracted from the script."
    )


def _dump_model(model: BaseModel) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


def _environment_model_validate(data: dict) -> EnvironmentInScene:
    if hasattr(EnvironmentInScene, "model_validate"):
        return EnvironmentInScene.model_validate(data)
    return EnvironmentInScene.parse_obj(data)


_INTERACTIVE_INITIALIZATION_GUIDELINE = (
    "- The provided script is the currently available opening story context, "
    "not necessarily the full story. Extract only environments visible or "
    "directly needed in this provided context. Do NOT infer future locations, "
    "future lighting changes, future damage, or future state changes beyond "
    "the provided script text.\n"
)


def _environment_prompt(
    structured_state_features: bool,
    interactive_benchmark_generation: bool = False,
) -> str:

    prompt = system_prompt_template_extract_environments
    if interactive_benchmark_generation:
        prompt = prompt.replace(
            "- Ensure that the language of all output values (not including keys) matches that used in the script.\n",
            "- Ensure that the language of all output values (not including keys) matches that used in the script.\n"
            + _INTERACTIVE_INITIALIZATION_GUIDELINE,
        )
    if structured_state_features:
        return prompt.replace(
            "__STRUCTURED_STATE_KEY_LIBRARY__",
            render_allowed_state_keys_prompt(),
        )
    return (
        prompt
        .replace("__STRUCTURED_STATE_KEY_LIBRARY__\n", "")
        .replace(
            "- state_features should provide a complete structured dictionary for that same INITIAL visible state_0. Include every environment state key listed in the output schema. Use *_details keys for concise visible text details and boolean keys for clear true/false visual questions. Use null when a key is unknown, not visually decidable, or not applicable. Do not write English values in all caps for emphasis.\n",
            "",
        )
    )



class EnvironmentExtractor:
    def __init__(
        self,
        chat_model,
    ):
        self.chat_model = chat_model

    @retry(
        stop=stop_after_attempt(3),
        after=after_func,
    )
    async def extract_environments(
        self,
        script: str,
        enable_structured_state_features: bool = False,
        interactive_benchmark_generation: bool = False,
    ) -> List[EnvironmentInScene]:
        enable_structured_state_features = False


        parser = PydanticOutputParser(
            pydantic_object=(
                ExtractEnvironmentsResponse
                if enable_structured_state_features
                else ExtractEnvironmentsWithoutStateFeaturesResponse
            )
        )
        
        messages = [
            SystemMessage(content=_environment_prompt(
                enable_structured_state_features,
                interactive_benchmark_generation=interactive_benchmark_generation,
            ).format(format_instructions=parser.get_format_instructions())),
            HumanMessage(content=human_prompt_template_extract_environments.format(script=script)),
        ]

        chain = self.chat_model | parser

        response = await chain.ainvoke(messages)

        if enable_structured_state_features:
            return response.environments
        return [
            _environment_model_validate({**_dump_model(item), "state_features": {}})
            for item in response.environments
        ]
