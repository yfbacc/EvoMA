import logging
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.chat_models.base import BaseChatModel
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Union
from tenacity import retry, stop_after_attempt
from interfaces import CharacterInScene
from langchain_core.messages import HumanMessage, SystemMessage

from agentic_memory.state_feature_schema import (
    render_allowed_state_keys_prompt,
    render_dynamic_state_keys_prompt,
)
from utils.retry import after_func


system_prompt_template_extract_characters = \
"""
[Role]
You are a top-tier movie script analysis expert.

[Task]
Your task is to analyze the provided script and extract all relevant character information.

[Input]
You will receive a script enclosed within <SCRIPT> and </SCRIPT>.

Below is a simple example of the input:

<SCRIPT>
A young woman sits alone at a table, staring out the window. She takes a sip of her coffee and sighs. The liquid is no longer warm, just a bitter reminder of the time that has passed. Outside, the world moves in a blur of hurried footsteps and distant car horns, but inside the quiet café, time feels thick and heavy.
Her finger traces the rim of the ceramic mug, following the imperfect circle over and over. The decision she had to make was supposed to be simple—a mere checkbox on the form of her life. Yesor No. Stayor Go. Yet, it had rooted itself in her chest, a tangled knot of fear and longing.
</SCRIPT>

[Output]
{format_instructions}


[Guidelines]
- Ensure that the language of all output values(not include keys) matches that used in the script.
- Group all names referring to the same entity under one character. Select the most appropriate name as the character's identifier. If the person is a real famous person, the real person's name should be retained (e.g., Elon Musk, Bill Gates)
- If the character's name is not mentioned, you can use reasonable pronouns to refer to them, including using their occupation or notable physical traits. For example, "the young woman" or "the barista".
- For background characters in the script, you do not need to consider them as individual characters.
- If a character's traits are not described or only partially outlined in the script, you need to design plausible features based on the context to make their characteristics more complete and detailed, ensuring they are vivid and evocative.
- In static_features, describe the character's stable identity: physical appearance, physique, face, hair, body shape, and other relatively unchanging features.
- In state_description, describe the visual state text for this character's INITIAL visible state only. This is state_0 for the character memory. It should describe the character's clothing worn on the body, hairstyle if it may vary, wearable accessories, and body-visible condition at the beginning of the video or at the character's first visible appearance.
- In state_features, provide a complete structured dictionary for that same INITIAL visible state_0. Include every character state key listed in the output schema. Use *_details keys for concise visible text details and boolean keys for clear true/false visual questions. Use null when a key is unknown, not visually decidable, or not applicable. Do not write English values in all caps for emphasis.
__STRUCTURED_STATE_KEY_LIBRARY__
- state_description MUST NOT summarize the whole script. MUST NOT include clothing changes, stains, damage, injuries, wetness, removed items, outfit changes, or equipment states that appear only later in the story. Later appearances are discovered by runtime UPDATE actions and become state_1, state_2, and so on.
- state_description MUST NOT store independent props or objects that can be picked up, put down, transferred, opened, closed, broken, consumed, or filled. A character holding a cup, key, ball, bag, weapon, letter, phone, or similar object is not a character state. If such an object matters across shots, it belongs in noteworthy memory.
- Worn clothing and body-visible condition belong to character memory. Clothing that is separate from the body, such as a jacket folded on a chair, shoes lying on the floor, or a helmet held before being worn, may be a noteworthy object until it becomes part of the character's worn appearance.
- Don't include any information about the character's personality, role, or relationships with others in either static_features, state_description, or state_features.
- When designing character features, within reasonable limits, different character appearances should be made more distinct from each other.
- The description of characters should be detailed, avoiding the use of abstract terms. Instead, employ descriptions that can be visualized—such as specific clothing colors and concrete physical traits (e.g., large eyes, a high nose bridge).
"""


human_prompt_template_extract_characters = \
"""
<SCRIPT>
{script}
</SCRIPT>
"""


class ExtractCharactersResponse(BaseModel):
    characters: List[CharacterInScene] = Field(
        ..., description="A list of characters extracted from the script."
    )


StateFeatureValue = Optional[Union[bool, str, List[str]]]


class DynamicCharacterInScene(CharacterInScene):
    state_features: Dict[str, StateFeatureValue] = Field(
        default_factory=dict,
        description=(
            "A detailed and comprehensive dynamic dictionary for the "
            "character's initial visible state. Include stable visible "
            "appearance and worn clothing from head to toe even when they are "
            "not expected to change, including lower-body clothing and "
            "footwear when visible. Do not describe independent held, carried, "
            "or operated objects as character state. Keys may use the "
            "reference library or descriptive custom lower_snake_case names. "
            "Each key must have a distinct purpose."
        ),
    )


class ExtractDynamicCharactersResponse(BaseModel):
    characters: List[DynamicCharacterInScene] = Field(
        ..., description="A list of characters with dynamic structured state fields."
    )


class CharacterInSceneWithoutStateFeatures(BaseModel):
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
        description="The stable visual appearance of the character.",
    )
    state_description: str = Field(
        description=(
            "The visual description for the character's current state. During "
            "initialization this is the initial visible state only."
        ),
    )
    voice_description: Optional[str] = Field(
        default=None,
        description="A description of the character's voice traits.",
    )
    voice_reference_audio: Optional[str] = Field(
        default=None,
        description="Path to the reference audio file for this character's voice.",
    )


class ExtractCharactersWithoutStateFeaturesResponse(BaseModel):
    characters: List[CharacterInSceneWithoutStateFeatures] = Field(
        ..., description="A list of characters extracted from the script."
    )


def _dump_model(model: BaseModel) -> dict:
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()


def _character_model_validate(data: dict) -> CharacterInScene:
    if hasattr(CharacterInScene, "model_validate"):
        return CharacterInScene.model_validate(data)
    return CharacterInScene.parse_obj(data)


_INTERACTIVE_INITIALIZATION_GUIDELINE = (
    "- The provided script is the currently available opening story context, "
    "not necessarily the full story. Extract only characters visible or "
    "directly needed in this provided context. Do NOT infer future characters, "
    "future outfits, future damage, or future state changes beyond the "
    "provided script text.\n"
)


def _character_prompt(
    structured_state_features: bool,
    enable_full_dictionary_tracking: bool = True,
    interactive_benchmark_generation: bool = False,
) -> str:

    prompt = system_prompt_template_extract_characters
    if interactive_benchmark_generation:
        prompt = prompt.replace(
            "- Ensure that the language of all output values(not include keys) matches that used in the script.\n",
            "- Ensure that the language of all output values(not include keys) matches that used in the script.\n"
            + _INTERACTIVE_INITIALIZATION_GUIDELINE,
        )
    if structured_state_features:
        if not enable_full_dictionary_tracking:
            prompt = prompt.replace(
                "- In state_features, provide a complete structured dictionary for that same INITIAL visible state_0. Include every character state key listed in the output schema. Use *_details keys for concise visible text details and boolean keys for clear true/false visual questions. Use null when a key is unknown, not visually decidable, or not applicable. Do not write English values in all caps for emphasis.\n",
                "- In state_features, provide a detailed and comprehensive structured visual portrait for that same INITIAL visible state_0. Describe the visible character as a complete current visual state, not only as a list of future changes. Include stable visible features and current worn appearance from head to toe even when those details are not expected to change, such as hair, face, upper-body clothing, outerwear, lower-body clothing or skirt/dress details, footwear, hand appearance such as gloves or bandages, wearable accessories, and visible body condition. Do NOT include pose, gait, blocking, camera framing, current location, or independent held, carried, operated, or nearby objects in character state; hand details may describe the visible hands or worn handwear, but not the separate object being held. Dynamic field selection determines how the character is represented, NOT how little information should be retained. Use fields with distinct descriptive purposes; prefer reference-library keys when they fit, but create a descriptive lower_snake_case key when no reference key represents the information cleanly. Do NOT create overlapping fields for the same visual fact, and do not omit an applicable visible category merely because it remains stable. Values may be specific descriptive text, boolean true/false, lists of descriptive text values, or null when unknown or not applicable. Do not write English values in all caps for emphasis.\n",
            )
            return prompt.replace(
                "__STRUCTURED_STATE_KEY_LIBRARY__",
                render_dynamic_state_keys_prompt(
                    interactive_benchmark_generation=(
                        interactive_benchmark_generation
                    ),
                ),
            )
        return prompt.replace(
            "__STRUCTURED_STATE_KEY_LIBRARY__",
            render_allowed_state_keys_prompt(),
        )
    return (
        prompt
        .replace("__STRUCTURED_STATE_KEY_LIBRARY__\n", "")
        .replace(
            "- In state_features, provide a complete structured dictionary for that same INITIAL visible state_0. Include every character state key listed in the output schema. Use *_details keys for concise visible text details and boolean keys for clear true/false visual questions. Use null when a key is unknown, not visually decidable, or not applicable. Do not write English values in all caps for emphasis.\n",
            "",
        )
        .replace(
            "- Don't include any information about the character's personality, role, or relationships with others in either static_features, state_description, or state_features.\n",
            "- Don't include any information about the character's personality, role, or relationships with others in either static_features or state_description.\n",
        )
    )



class CharacterExtractor:
    def __init__(
        self,
        chat_model,
    ):
        self.chat_model = chat_model

    @retry(
        stop=stop_after_attempt(3),
        after=after_func,
    )
    async def extract_characters(
        self,
        script: str,
        enable_structured_state_features: bool = False,
        enable_full_dictionary_tracking: bool = True,
        interactive_benchmark_generation: bool = False,
    ) -> List[CharacterInScene]:


        if enable_structured_state_features:
            response_model = (
                ExtractCharactersResponse
                if enable_full_dictionary_tracking
                else ExtractDynamicCharactersResponse
            )
        else:
            response_model = ExtractCharactersWithoutStateFeaturesResponse
        parser = PydanticOutputParser(pydantic_object=response_model)
        
        messages = [
            SystemMessage(content=_character_prompt(
                enable_structured_state_features,
                enable_full_dictionary_tracking=enable_full_dictionary_tracking,
                interactive_benchmark_generation=interactive_benchmark_generation,
            ).format(format_instructions=parser.get_format_instructions())),
            HumanMessage(content=human_prompt_template_extract_characters.format(script=script)),
        ]

        chain = self.chat_model | parser

        response = await chain.ainvoke(messages)

        if enable_structured_state_features:
            return response.characters
        return [
            _character_model_validate({**_dump_model(item), "state_features": {}})
            for item in response.characters
        ]
