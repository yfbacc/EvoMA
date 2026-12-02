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
from interfaces import CharacterInScene, CharacterState, ImageOutput
from langchain_core.messages import HumanMessage, SystemMessage
from agentic_memory.state_feature_schema import non_null_state_features


_REFERENCE_CARD_BACKGROUND = """
Reference-card isolation is mandatory. Render a uniform seamless pure-white
(#FFFFFF) background from edge to edge. Do not add scenery, a horizon, a ground
plane, floor texture, architecture, vegetation, weather, props, text, borders,
or environmental lighting. Any Style instruction applies only to the character,
never to the background.
"""


def _with_reference_card_background(prompt: str) -> str:
    return f"{prompt.rstrip()}\n\n{_REFERENCE_CARD_BACKGROUND.strip()}\n"


prompt_template_front = \
"""
Generate a full-body, front-view portrait of character {identifier} based on the following description, with a pure white background. The character should be centered in the image, with full body visible. Gazing straight ahead. Use a neutral diagnostic pose that clearly exposes the target state; keep limbs relaxed only when doing so does not hide or distort a changed region. Natural expression.
Use provider-safe portrait design. Preserve identity and outfit intent, but keep the character non-explicit and non-sexualized. If the description implies exposure or a vulnerable body state, depict appropriate costume/suit/robe/armor/fabric coverage, silhouette, cropped framing, or other non-explicit visual staging. Avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.
This is the character's initial state_0 portrait. Use only the static features and the initial state description below. MUST NOT add later-story clothing, stains, damage, injuries, wetness, removed items, or carried props unless they are explicitly part of the initial state description. Independent props that can be picked up, put down, opened, closed, broken, or transferred are not part of this character portrait.

If source evidence images are provided, use them as visual evidence for the
current character state. A full-frame primary evidence image establishes the
completed state in context; a tighter evidence crop, when present, establishes
the changed region at higher detail. Preserve stable identity from the static
features, and use the evidence for state-visible details such as worn clothing,
wearable accessories, hairstyle state, body shape or body-part condition,
attachments, stains, wetness, or clothing damage. Preserve visible coverage,
relative scale, geometry, topology, material, and attachment boundaries.
MUST NOT invent additional appearance changes that are not supported by the
evidence or the state description.

Features: {features}
Style: {style}
"""

prompt_template_front_with_ref = \
"""
Generate a full-body, front-view portrait of character {identifier} based on the following description and the provided reference frame (Image 0), with a pure white background. The character should be centered in the image, with full body visible. Gazing straight ahead. Standing with arms relaxed at sides. Natural expression.
Use provider-safe portrait design. Preserve identity and outfit intent, but keep the character non-explicit and non-sexualized. If the description implies exposure or a vulnerable body state, depict appropriate costume/suit/robe/armor/fabric coverage, silhouette, cropped framing, or other non-explicit visual staging. Avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.
This is the character's initial state_0 portrait. Use only the static features and the initial state description below. MUST NOT add later-story clothing, stains, damage, injuries, wetness, removed items, or carried props unless they are explicitly part of the initial state description. Independent props that can be picked up, put down, opened, closed, broken, or transferred are not part of this character portrait.

Image 0 is a visual reference for the character's stable identity. It may be
an existing portrait or a source evidence frame. Use it to match the
character's face, body shape, hair, skin tone, and stable identity as closely
as possible. If Image 0 contains later-story outfit changes, stains, damage,
held props, or removed items that are not described in the initial state
description, ignore those timeline artifacts.

If additional source evidence images are provided, use them as authoritative
visual evidence for the current character state. A full-frame primary evidence
image establishes context; a tighter evidence crop, when present, establishes
the changed region at higher detail and overrides Image 0 there. Preserve
stable identity from Image 0 and the static features, and use the evidence for
state-visible details such as worn clothing, wearable accessories, hairstyle,
body shape or body-part condition, attachments, stains, wetness, or clothing
damage. Preserve visible coverage, relative scale, geometry, topology,
material, and attachment boundaries. MUST NOT invent additional appearance
changes unsupported by the evidence or the state description.

Features: {features}
Style: {style}
"""

prompt_template_side = \
"""
Generate a full-body, side-view portrait of character {identifier} based on the provided front-view portrait, with a pure white background. The character should be centered in the image, with full body visible. Facing left. Standing with arms relaxed at sides.
Use provider-safe portrait design. Keep the character non-explicit and non-sexualized; avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.
"""

prompt_template_back = \
"""
Generate a full-body, back-view portrait of character {identifier} based on the provided front-view portrait, with a pure white background. The character should be centered in the image, with full body visible. No facial features should be visible.
Use provider-safe portrait design. Keep the character non-explicit and non-sexualized; avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.
"""


# --- Character state bank: state-aware portrait prompts ---

prompt_template_state_front = \
"""
Generate a full-body, front-view portrait of character {identifier} based on the following description, with a pure white background. The character should be centered in the image, with full body visible. Gazing straight ahead. Standing with arms relaxed at sides. Natural expression.
Use provider-safe portrait design. Preserve identity and outfit intent, but keep the character non-explicit and non-sexualized. If the state implies exposure, damage, or a vulnerable body condition, depict it through costume/suit coverage, silhouette, cropped framing, fabric, armor, robe, equipment, or other non-explicit visual staging. Avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.

This portrait depicts the character in a SPECIFIC visual state: {state_label}.
Image 0 is the previous-state identity reference. Preserve the character's
identity and every feature that is not changed by the target state. A target
state may change clothing, accessories, surface condition, body shape, body
parts, silhouette, or attached elements when the description and visual
evidence support that change. In that situation the target-state evidence
overrides Image 0 only in the changed region.

Images after Image 0 are authoritative visual evidence of the completed target
state. A full-frame evidence image establishes context; a tighter evidence
crop, when present, establishes the changed region at higher detail. Preserve
the evidence's changed-part identity, coverage, relative scale, geometry,
material, part count/topology, attachment boundaries, and spatial distribution.
Canonicalize incidental pose and background only. Changing the pose MUST NOT
shrink, simplify, relocate, or reinterpret the changed morphology. Choose a
neutral diagnostic pose that keeps an asymmetric or silhouette-changing state
clearly visible; do not force a changed limb or attached element flush against
the body when that would hide its structure. MUST NOT invent appearance changes
unsupported by the evidence or state description.

Static features (DO NOT change): {static_features}
State description for this state: {state_description}
{state_features_block}
{visual_state_spec_block}
Style: {style}
"""

prompt_template_state_side = \
"""
Generate a full-body, side-view portrait of character {identifier} based on the provided front-view portrait of the same state (Image 0) and the side-view portrait from a previous state (Image 1), with a pure white background. The character should be centered in the image, with full body visible. Facing left. Use a neutral diagnostic pose that keeps the target-state structure visible; keep limbs relaxed only when that does not hide or distort a changed region.
Use provider-safe portrait design. Keep the character non-explicit and non-sexualized; avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.

Image 0 is the authoritative front portrait of the target state. Image 1 is a
previous-state side view used only for stable identity, unchanged proportions,
and general view orientation. Any target-state change visible in Image 0 or the
additional evidence images overrides Image 1 in the changed region. Preserve
changed morphology, coverage, relative scale, topology, and attachments while
converting it to the side view; do not revert it to the previous-state shape.
{visual_state_spec_block}
"""

prompt_template_state_back = \
"""
Generate a full-body, back-view portrait of character {identifier} based on the provided front-view portrait of the same state (Image 0) and the back-view portrait from a previous state (Image 1), with a pure white background. The character should be centered in the image, with full body visible. No facial features should be visible. Use a neutral diagnostic pose that keeps the target-state structure visible; keep limbs relaxed only when that does not hide or distort a changed region.
Use provider-safe portrait design. Keep the character non-explicit and non-sexualized; avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis.

Image 0 is the authoritative front portrait of the target state. Image 1 is a
previous-state back view used only for stable identity, unchanged proportions,
and general view orientation. Any target-state change visible in Image 0 or the
additional evidence images overrides Image 1 in the changed region. Preserve
changed morphology, coverage, relative scale, topology, and attachments while
converting it to the back view; do not revert it to the previous-state shape.
{visual_state_spec_block}
"""


def _visual_state_spec_block(visual_state_spec: Optional[Dict]) -> str:
    if not isinstance(visual_state_spec, dict) or not visual_state_spec:
        return ""
    return (
        "Evidence-derived visual state specification (preserve exactly where "
        "visually supported): "
        + json.dumps(visual_state_spec, ensure_ascii=False)
    )


class CharacterPortraitsGenerator:
    def __init__(
        self,
        image_generator,
    ):
        self.image_generator = image_generator


    async def generate_front_portrait(
        self,
        character: CharacterInScene,
        style: str,
        reference_image_path: Optional[str] = None,
        source_frame_paths: Optional[List[str]] = None,
    ) -> ImageOutput:
        features = "(static) " + character.static_features + "; (state) " + character.state_description
        visible_state_features = non_null_state_features(
            getattr(character, "state_features", None)
        )
        if visible_state_features:
            features += (
                "; (structured_state_features) "
                + json.dumps(visible_state_features, ensure_ascii=False)
            )
        ref_paths: List[str] = []
        if reference_image_path:
            prompt = prompt_template_front_with_ref.format(
                identifier=character.identifier_in_scene,
                features=features,
                style=style,
            )
            ref_paths = [reference_image_path]
        else:
            prompt = prompt_template_front.format(
                identifier=character.identifier_in_scene,
                features=features,
                style=style,
            )
        prompt = _with_reference_card_background(prompt)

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
            )
        return image_output

    async def generate_side_portrait(
        self,
        character: CharacterInScene,
        front_image_path: str,
    ) -> ImageOutput:
        prompt = prompt_template_side.format(
            identifier=character.identifier_in_scene,
        )
        prompt = _with_reference_card_background(prompt)
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=[front_image_path],
            # size="1024x1024",
        )
        return image_output


    async def generate_back_portrait(
        self,
        character: CharacterInScene,
        front_image_path: str,
    ) -> ImageOutput:
        prompt = prompt_template_back.format(
            identifier=character.identifier_in_scene,
        )
        prompt = _with_reference_card_background(prompt)
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=[front_image_path],
            # size="512x512",
        )
        return image_output


    # --- Character state bank: state-aware portrait generation ---

    async def generate_state_front_portrait(
        self,
        character: CharacterInScene,
        state: CharacterState,
        style: str,
        prev_state_front_image_path: str,
        source_frame_paths: Optional[List[str]] = None,
        visual_state_spec: Optional[Dict] = None,
    ) -> ImageOutput:
        """Generate a front-view portrait for a specific character state.

        Uses the previous state's front portrait as a reference to maintain
        face / body consistency while changing outfit details.
        """
        state_features_block = ""
        visible_state_features = non_null_state_features(
            getattr(state, "state_features", None)
        )
        if visible_state_features:
            state_features_block = (
                "Structured state features: "
                + json.dumps(visible_state_features, ensure_ascii=False)
            )
        prompt = prompt_template_state_front.format(
            identifier=character.identifier_in_scene,
            state_label=state.state_label or f"State {state.state_idx}",
            static_features=character.static_features,
            state_description=state.state_description,
            state_features_block=state_features_block,
            visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
            style=style,
        )
        prompt = _with_reference_card_background(prompt)
        ref_paths = [prev_state_front_image_path]

        # Append source frames as additional references
        if source_frame_paths:
            ref_paths.extend(source_frame_paths)

        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=ref_paths,
        )
        return image_output

    async def generate_state_side_portrait(
        self,
        character: CharacterInScene,
        state_front_image_path: str,
        prev_state_side_image_path: str,
        source_frame_paths: Optional[List[str]] = None,
        visual_state_spec: Optional[Dict] = None,
    ) -> ImageOutput:
        """Generate a side-view portrait for a specific character state.

        References both the current state's front portrait (for outfit) and
        the previous state's side portrait (for pose / body shape).
        """
        prompt = prompt_template_state_side.format(
            identifier=character.identifier_in_scene,
            visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
        )
        prompt = _with_reference_card_background(prompt)
        ref_paths = [state_front_image_path, prev_state_side_image_path]
        if source_frame_paths:
            ref_paths.extend(source_frame_paths)
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=ref_paths,
        )
        return image_output

    async def generate_state_back_portrait(
        self,
        character: CharacterInScene,
        state_front_image_path: str,
        prev_state_back_image_path: str,
        source_frame_paths: Optional[List[str]] = None,
        visual_state_spec: Optional[Dict] = None,
    ) -> ImageOutput:
        """Generate a back-view portrait for a specific character state.

        References both the current state's front portrait (for outfit) and
        the previous state's back portrait (for pose / body shape).
        """
        prompt = prompt_template_state_back.format(
            identifier=character.identifier_in_scene,
            visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
        )
        prompt = _with_reference_card_background(prompt)
        ref_paths = [state_front_image_path, prev_state_back_image_path]
        if source_frame_paths:
            ref_paths.extend(source_frame_paths)
        image_output = await self.image_generator.generate_single_image(
            prompt=prompt,
            reference_image_paths=ref_paths,
        )
        return image_output
