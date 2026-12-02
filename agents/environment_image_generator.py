import logging
import os
import asyncio
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.chat_models.base import BaseChatModel
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from interfaces import EnvironmentInScene, ImageOutput
from langchain_core.messages import HumanMessage, SystemMessage



prompt_template_environment = \
"""
Generate a wide establishing shot of the environment "{identifier}" based on the following description, with no characters or people present. The image should capture the full scope of the location, showing the spatial layout and key architectural/environmental elements. Camera positioned to show maximum coverage of the space.
Use provider-safe environment design. Do not add explicit nudity, exposed intimate body detail, graphic injury, gore, blood, body-fluid emphasis, or sexualized imagery through murals, props, signage, screens, or decorations. If the setting is medical, underwater, fantasy, or science-fiction, emphasize architecture, equipment, lighting, atmosphere, and spatial layout.

Environment memory is location-level. Focus on architecture, fixed furniture,
fixtures, fixed landmarks, fixed set elements, non-prop lighting, weather, time
of day, location-level damage, durable visible condition of fixed elements, and
broad spatial arrangement. Do NOT introduce or emphasize movable story props
such as baskets, bouquets, fruit arrangements, cups, phones, keys, letters,
weapons, or hand-held objects unless they are explicitly part of fixed set
dressing. Do NOT use a movable or holdable prop as the source of the
environment's lighting, glow, beam, cast color, reflections, or local
illumination effects; those belong to prop/noteworthy memory.

If source evidence images are provided, use them as visual evidence for the
current environment state. A full-frame primary evidence image establishes
the completed state and spatial context; a tighter evidence crop, when
present, establishes a localized changed region at higher detail. Preserve the
stable place identity from Static Features, and use the source evidence for
dynamic state details such as non-prop lighting, weather,
wetness, damage, smoke, debris, cleanup, sky/window appearance, haze or
clarity, color temperature, broad atmospheric mood, broad spatial condition,
durable condition or orientation changes of fixed landmarks, built-in fixtures,
or fixed set elements, or other visible location-level changes. MUST NOT
invent additional state changes that are not supported by the evidence or the
state description.
If source evidence shows light from a movable or holdable prop, do not turn
that prop light into an environment-state feature. Use only non-prop lighting
such as daylight, weather light, sky/window light, built-in fixtures, or fixed
set elements for the environment reference.

Location Type: {location_type}
Static Features: {static_features}
State description: {state_description}
{state_features_block}
{visual_state_spec_block}
Style: {style}
"""

prompt_template_environment_state = \
"""
Generate a wide establishing shot of the environment "{identifier}" in a NEW atmospheric state, based on the following description, with no characters or people present. The image should capture the full scope of the location, showing the spatial layout and key architectural/environmental elements. Camera positioned to show maximum coverage of the space.
Use provider-safe environment design. Do not add explicit nudity, exposed intimate body detail, graphic injury, gore, blood, body-fluid emphasis, or sexualized imagery through murals, props, signage, screens, or decorations. If the setting is medical, underwater, fantasy, or science-fiction, emphasize architecture, equipment, lighting, atmosphere, and spatial layout.

IMPORTANT: The reference image (Image 0) shows the SAME location in a previous
state. The spatial layout, architectural elements, fixed furniture, fixtures,
fixed landmarks, and fixed set elements that are NOT explicitly changed MUST
remain identical in shape, position, and design. Changes allowed: atmosphere,
non-prop lighting, weather, time-of-day, location-level damage, broad spatial
condition, and durable visible changes to fixed furniture, built-in fixtures,
fixed landmarks, fixed set elements, or layout when the new state description
explicitly includes them.

If source evidence images are provided after the previous-state reference,
use them as visual evidence for the new state. A full-frame primary evidence
image establishes the completed state and spatial context; a tighter evidence
crop, when present, establishes a localized changed region at higher detail
and overrides the previous state there. Preserve the stable place identity
from Image 0 and Static Features, and use the evidence for dynamic state details such as
non-prop lighting, weather, wetness, damage, smoke, debris, cleanup, sky/window
appearance, haze or clarity, color temperature, broad atmospheric mood, broad
spatial condition, durable condition or orientation changes of fixed landmarks,
built-in fixtures, or fixed set elements, or other visible location-level
changes. Keep visible
state-change positions, extent, and continuity as close to the evidence as the
wide establishing view allows. MUST NOT invent additional state changes that
are not supported by the evidence or the new state description.

Environment memory is location-level. Do NOT add, remove, or emphasize
movable story props such as baskets, bouquets, fruit arrangements, cups,
phones, keys, letters, weapons, food being consumed, or hand-held objects as
environment-state changes. Those belong to prop/noteworthy memory unless
they have become fixed set dressing or have caused visible location-level
damage.
Light emitted by a movable or holdable prop is also prop/noteworthy memory,
including its glow, beam, cast color, reflections, and local illumination
effects. Do NOT make prop-originated light the environment's key light or
state change. Keep environment lighting grounded in daylight, weather,
sky/window light, built-in fixtures, or fixed set elements.

Location Type: {location_type}
Static Features (keep unchanged unless explicitly overridden): {static_features}
New state description / Changes: {state_description}
{state_features_block}
{visual_state_spec_block}
Style: {style}
"""


def _visual_state_spec_block(visual_state_spec: Optional[Dict]) -> str:
    if not isinstance(visual_state_spec, dict) or not visual_state_spec:
        return ""
    return (
        "Evidence-derived visual state specification (preserve exact visible "
        "extent, geometry, layout relationships, material, and attachments): "
        + json.dumps(visual_state_spec, ensure_ascii=False)
    )


class EnvironmentImageGenerator:
    def __init__(
        self,
        image_generator,
    ):
        self.image_generator = image_generator


    async def generate_environment_image(
        self,
        environment: EnvironmentInScene,
        style: str,
        reference_image_path: Optional[str] = None,
        source_frame_paths: Optional[List[str]] = None,
        spatial_constraints: Optional[str] = None,
        visual_state_spec: Optional[Dict] = None,
    ) -> ImageOutput:
        """Generate an environment image.

        Args:
            environment: Environment description.
            style: Visual style.
            reference_image_path: Optional path to a previous state's image.
                When provided, the generator uses image-editing mode to
                preserve unchanged elements (layout, architecture) while
                allowing atmosphere, non-prop lighting, and explicitly
                described physical changes (damage, fixed layout changes,
                moved fixed furniture, fixed landmark condition changes, etc.).
            source_frame_paths: Optional list of VLM-selected video source
                frames to use as additional references.
            spatial_constraints: Optional location-level spatial layout guidance
                aggregated from storyboard shots in the same environment.
        """
        ref_paths: List[str] = []
        state_features_block = ""
        if getattr(environment, "state_features", None):
            state_features_block = (
                "Structured state features: "
                + json.dumps(environment.state_features, ensure_ascii=False)
            )
        if reference_image_path and os.path.exists(reference_image_path):
            prompt = prompt_template_environment_state.format(
                identifier=environment.identifier_in_scene,
                location_type=environment.location_type,
                static_features=environment.static_features,
                state_description=environment.state_description,
                state_features_block=state_features_block,
                visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
                style=style,
            )
            ref_paths = [reference_image_path]
        else:
            prompt = prompt_template_environment.format(
                identifier=environment.identifier_in_scene,
                location_type=environment.location_type,
                static_features=environment.static_features,
                state_description=environment.state_description,
                state_features_block=state_features_block,
                visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
                style=style,
            )

        if spatial_constraints:
            prompt += (
                "\n\n[Spatial Guidance from Storyboard]\n"
                "The following location-level layout has been planned for this "
                "environment. Preserve these architectural, fixture, fixed-furniture, "
                "non-prop lighting, and broad spatial relationships. Do not introduce "
                "movable story props from this guidance unless they are fixed set "
                "dressing or have caused location-level damage. Do not preserve a "
                "movable prop's glow, beam, cast color, reflections, or local "
                "illumination effects as environment lighting:\n"
                f"{spatial_constraints}"
            )

        # Append source frames as additional references
        if source_frame_paths:
            ref_paths.extend(source_frame_paths)

        if ref_paths:
            image_output = await self.image_generator.generate_single_image(
                prompt=prompt,
                reference_image_paths=ref_paths,
            )
        else:
            image_output = await self.image_generator.generate_single_image(
                prompt=prompt,
                image_size="1K",
            )
        return image_output
