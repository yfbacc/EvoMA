import json
from typing import List, Optional

from interfaces import ImageOutput, NoteworthyInScene


prompt_template_noteworthy = \
"""
Generate a clean reference image of the noteworthy object "{identifier}" based on the following description, with a pure white background. The object should be centered, fully visible, isolated from any scene, and shown as ONE single object reference.

This is the noteworthy object's initial state_0 reference. Use only the static identity and the initial state description below. MUST NOT add later-story damage, stains, wetness, opened/closed changes, filled/empty changes, ownership transfer, relocation, final transformed condition, or any other later state unless it is explicitly part of the state description.

The output MUST contain exactly one primary noteworthy object/detail: "{identifier}". Do NOT add companion objects, duplicate copies, alternate versions, character body parts, hands, environment, camera framing marks, text labels, collage layout, split panels, or extra props. If the description mentions other objects or characters, use them only to understand context and OMIT them from the image unless they are physically attached parts of "{identifier}".

Use provider-safe object design. Avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, body-fluid emphasis, or sexualized imagery on the object, its markings, labels, or decorations. If the source implies sensitive content, express it through non-explicit cinematic object design.

If source evidence images are provided, use them as visual evidence for the
current object/detail state. A full-frame primary evidence image establishes
the completed state in context; a tighter evidence crop, when present,
establishes the changed region at higher detail. Preserve stable identity from
Static identity, and use the evidence for state details such as contents, condition, wetness,
damage, opened/closed state, marking changes, persistent location cue, or
relation to a character. MUST NOT invent additional object changes that are
not supported by the evidence or the state description.

Static identity: {static_features}
State description: {state_description}
{state_features_block}
{visual_state_spec_block}
Narrative significance: {narrative_significance}
Style: {style}
"""


prompt_template_noteworthy_with_ref = \
"""
Generate a clean reference image of the noteworthy object "{identifier}" based on the following description and the provided reference/source image(s), with a pure white background. The object should be centered, fully visible, isolated from the scene, and shown as ONE single object reference.

This image depicts one SPECIFIC noteworthy visual state: the state description below. Preserve the object's stable identity while changing only the contents, condition, ownership/location cue, or relation described in the state description. MUST NOT blend in other states from the story or show multiple versions of the object.

Use the provided image(s) only as evidence for the object's identity and current state. Extract the object itself from the scene and remove characters, hands, background, camera composition, and unrelated props. Do NOT output a crop of the whole frame. Do NOT include text labels, collage layout, split panels, duplicate copies, alternate versions, or extra props unless they are physically attached parts of "{identifier}".

The previous-state reference anchors stable identity and unchanged parts. A
full-frame primary evidence image establishes the completed target state in
context; a tighter evidence crop, when present, establishes the changed region
at higher detail and overrides the previous state there. Preserve visible
extent, relative scale, geometry, part count/topology, material and attachment
boundaries. Use the source evidence for state details such as contents, condition, wetness,
damage, opened/closed state, marking changes, persistent location cue, or
relation to a character. MUST NOT invent additional object changes that are
not supported by the evidence or the state description.

Use provider-safe object design. Avoid explicit nudity, exposed intimate body detail, graphic injury, gore, blood, body-fluid emphasis, or sexualized imagery on the object, its markings, labels, or decorations. If the source implies sensitive content, express it through non-explicit cinematic object design.

Static identity: {static_features}
State description: {state_description}
{state_features_block}
{visual_state_spec_block}
Narrative significance: {narrative_significance}
Style: {style}
"""


def _visual_state_spec_block(visual_state_spec: Optional[dict]) -> str:
    if not isinstance(visual_state_spec, dict) or not visual_state_spec:
        return ""
    return (
        "Evidence-derived visual state specification (preserve exact visible "
        "extent, geometry, part structure, material, and attachments): "
        + json.dumps(visual_state_spec, ensure_ascii=False)
    )


class NoteworthyImageGenerator:
    def __init__(self, image_generator):
        self.image_generator = image_generator

    async def generate_noteworthy_image(
        self,
        noteworthy: NoteworthyInScene,
        style: str,
        reference_image_path: Optional[str] = None,
        source_frame_paths: Optional[List[str]] = None,
        visual_state_spec: Optional[dict] = None,
    ) -> ImageOutput:
        ref_paths: List[str] = []
        state_features_block = ""
        if getattr(noteworthy, "state_features", None):
            state_features_block = (
                "Structured state features: "
                + json.dumps(noteworthy.state_features, ensure_ascii=False)
            )
        if reference_image_path:
            prompt = prompt_template_noteworthy_with_ref.format(
                identifier=noteworthy.identifier_in_scene,
                static_features=noteworthy.static_features,
                state_description=noteworthy.state_description,
                state_features_block=state_features_block,
                visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
                narrative_significance=noteworthy.narrative_significance,
                style=style,
            )
            ref_paths.append(reference_image_path)
        else:
            prompt = prompt_template_noteworthy.format(
                identifier=noteworthy.identifier_in_scene,
                static_features=noteworthy.static_features,
                state_description=noteworthy.state_description,
                state_features_block=state_features_block,
                visual_state_spec_block=_visual_state_spec_block(visual_state_spec),
                narrative_significance=noteworthy.narrative_significance,
                style=style,
            )
        if source_frame_paths:
            ref_paths.extend(source_frame_paths)
        kwargs = {"prompt": prompt}
        if ref_paths:
            kwargs["reference_image_paths"] = ref_paths
        else:
            kwargs["image_size"] = "1K"
        return await self.image_generator.generate_single_image(**kwargs)
