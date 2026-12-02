import logging
import os
import json
import re
from typing import Dict, List, Tuple, Optional
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from pydantic import BaseModel, Field
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from utils.image import image_path_to_b64, create_mosaic_image, MOSAIC_POSITION_LABELS, MOSAIC_LAYOUT_DESCRIPTIONS

from utils.retry import after_func

human_prompt_template_select_reference_images = \
"""
<FRAME_DESC>
{frame_description}
</FRAME_DESC>
"""


class MosaicTextPrompt(BaseModel):
    text_prompt: str = Field(
        description="Text description to guide the image generation. Reference specific sub-images using 'Image N (position)' format, where N is the mosaic panel index and position is the sub-image location within the panel (e.g., 'Image 0 (top-left)', 'Image 1 (right half)'). For example: 'Create an image following the given description: The girl is standing in the garden. The girl\\'s appearance should reference Image 0 (top-left). The garden background should reference Image 1 (left half).'",
        examples=[
            "Create an image following the given description: \nA medium shot of the sunny garden. Lily is in the center, holding a flower basket. Lily's appearance should reference Image 0 (top-left). Mom's appearance should reference Image 0 (top-right). The garden background should reference Image 1 (left half). The overall color tone should reference Image 1 (right half).",
        ]
    )


# ---------------------------------------------------------------------------
# Mosaic mode: multimodal prompt generation with mosaic panels
# ---------------------------------------------------------------------------
system_prompt_template_generate_mosaic_prompt = \
"""
[Role]
You are a professional visual creation assistant skilled in multimodal image analysis and reasoning.

[Task]
Generate a precise text prompt to guide an image generation model. The reference images provided are mosaic panels — each panel contains one or more sub-images arranged in a specific layout and carries a visible black banner at the top that reads "Image N" (where N is the panel index). You can rely on that on-image banner to disambiguate which panel is which. The text prompt must clearly reference specific sub-images by their panel index and position within the panel.

Each panel contains reference images from a single category.

[Input]
You will receive:
- A text description of the target frame enclosed in <FRAME_DESC>...</FRAME_DESC>.
- Mosaic panels as images, each accompanied by a text description listing its sub-images and their positions within the panel. The mosaic panels are enclosed within <SEQ_IMAGES> and </SEQ_IMAGES>.

Sub-image position labels per layout:
- 1 sub-image: (the full image)
- 2 sub-images side by side: (left half), (right half)
- 3 sub-images in 2×2 grid (bottom-right empty): (top-left), (top-right), (bottom-left)
- 4 sub-images in 2×2 grid: (top-left), (top-right), (bottom-left), (bottom-right)

Below is an example of the input format:
<FRAME_DESC>
[Camera 1] Medium shot of the sunny garden. Lily is in the center of the frame picking red wildflowers from a bush, while Mom watches from behind.
</FRAME_DESC>

<SEQ_IMAGES>
Image 0: a mosaic panel containing 3 sub-image(s) arranged in a 2×2 grid (bottom-right is empty):
  - (top-left): [Environment Memory v0] Garden Edge - Daytime natural lighting.
  - (top-right): [Character Memory v1] Lily front view - Wearing a white summer dress.
  - (bottom-left): [Character Memory v0] Mom front view - Wearing a light blue denim apron.
[Image 0 here]
Image 1: a mosaic panel containing 3 sub-image(s) arranged in a 2×2 grid (bottom-right is empty):
  - (top-left): [Character Memory v0] Mom back view - Wearing a light blue denim apron.
  - (top-right): [Noteworthy Memory] Lily's wicker basket now contains daisy flowers plus two freshly picked red wildflowers.
[Image 1 here]
Image 2: a mosaic panel containing 2 sub-image(s) arranged side by side:
  - (left half): Reference from parent shot 3.
  - (right half): Prior frame from shot 2.
[Image 2 here]
</SEQ_IMAGES>

[Output]
Generate a text_prompt that:
1. Describes ONE single cohesive target image to create (a single photographic frame — NOT a collage, NOT a grid, NOT split panels, NOT a diptych / triptych).
2. References specific sub-images using the format "Image N (position)" where N is the panel index and position is the sub-image's location label (e.g., "Image 0 (top-left)", "Image 1 (right half)", "Image 2 (the full image)"). These references are only for guiding appearance/content; they must NEVER be copied as the output layout.
3. Clearly maps each visual element in the target frame (characters, environment, noteworthy objects, etc.) to the appropriate sub-image reference.
4. Begins with a clear one-sentence directive that anchors the output as a single frame, e.g. "Generate a single unified photographic frame (one continuous image, no collage, no split panels, no grid)." before any "Image N" reference.

{format_instructions}

[Guidelines]
- Ensure the text prompt language matches the frame description language.
- Use provider-safe visual language. Preserve the frame description and reference mapping, but avoid explicit nudity, sexualized framing, exposed intimate body detail, graphic injury, gore, blood, or body-fluid emphasis. When a sensitive scene must be shown, describe non-explicit cinematic staging such as costume/suit coverage, silhouette, cropped framing, lighting, water, equipment, blanket, robe, armor, or environmental occlusion. MUST NOT add unsafe trigger wording that is not required by the frame.
- The output is ONE single image that depicts the scene described in <FRAME_DESC>. The mosaic panels are references for appearance only; do NOT instruct the generator to reproduce mosaic layouts, grids, side-by-side views, or multiple sub-frames in the output.
- Use the exact position labels as provided in the panel descriptions (e.g., "(top-left)", "(left half)", "(the full image)") strictly to identify WHICH sub-image a given element is borrowed from, never to describe output composition.
- For each character in the target frame, reference its character portrait sub-image for identity/appearance.
- For the environment/background, reference the environment sub-image.
- When an [Environment Memory] reference is provided, text_prompt MUST explicitly cite that environment image. Even in close-up, macro, insert, or tightly cropped frames, use it to anchor the visible background, spatial context, ambient lighting, weather, surface condition, set architecture, or other environment cues that remain visible or implied by the shot.
- For noteworthy visual state changes, reference the corresponding sub-image. Style guidance is text-only and is provided outside the image references.
- Agentic memory references are the authoritative source for current visible state. If <FRAME_DESC> conflicts with [Character Memory], [Environment Memory], or [Noteworthy Memory] reference descriptions, MUST follow the memory reference for appearance, clothing, environment state, object state, stains, damage, and other persistent state. Use <FRAME_DESC> for composition, action, pose, camera, and spatial relationship.
- Build text_prompt from <FRAME_DESC> and the selected memory references. Do NOT add inferred state changes, damage, repairs, missing items, new objects, altered clothing, altered lighting, or other visual consequences unless they are explicitly described by <FRAME_DESC> or supported by the memory reference descriptions. When the cause of a visible action is ambiguous, describe only the visible action and preserve the referenced state.
- Keep the prompt concise but ensure every important visual element has a clear reference.
- Do not reference sub-images that are clearly irrelevant to the target frame.
- Never include phrases like "arranged in a grid", "split screen", "side by side comparison", "two panels", "top half / bottom half" when describing the OUTPUT; such phrases are allowed only inside "Image N (position)" reference clauses.
"""


class ReferenceImageSelector:
    def __init__(self, chat_model):
        self.chat_model = chat_model

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(OutputParserException),
        after=after_func,
    )
    async def select_budgeted_reference_images_and_generate_prompt(
        self,
        *,
        reference_groups: Dict[str, List[Tuple[str, str]]],
        frame_description: str,
        mosaic_output_dir: Optional[str] = None,
        mosaic_filename_prefix: str = "mosaic",
        pool_log_path: Optional[str] = None,
    ):
        """Budgeted hard-include reference selection.

        This path is intentionally deterministic. The I2V pipeline uses three
        category-separated reference groups:
        - environment references only
        - character references only
        - noteworthy references only

        In mosaic mode the references are grouped semantically in environment,
        visible-character, then noteworthy order. Empty groups are omitted and
        the remaining panels are numbered consecutively from zero.
        """
        return await self._select_budgeted_and_mosaic(
            reference_groups=reference_groups,
            frame_description=frame_description,
            mosaic_output_dir=mosaic_output_dir,
            mosaic_filename_prefix=mosaic_filename_prefix,
            pool_log_path=pool_log_path,
        )

    async def _select_budgeted_and_mosaic(
        self,
        *,
        reference_groups: Dict[str, List[Tuple[str, str]]],
        frame_description: str,
        mosaic_output_dir: Optional[str] = None,
        mosaic_filename_prefix: str = "mosaic",
        pool_log_path: Optional[str] = None,
    ):
        panel_groups = self._budgeted_panel_groups(reference_groups, frame_description)
        if mosaic_output_dir is None:
            import tempfile
            mosaic_output_dir = tempfile.mkdtemp(prefix="mosaic_")
        os.makedirs(mosaic_output_dir, exist_ok=True)

        mosaic_pairs = []
        panel_payload = [
            ("environment references", panel_groups.get("environment", [])),
            ("visible characters", panel_groups.get("characters", [])),
            ("noteworthy visual states", panel_groups.get("noteworthy", [])),
        ]
        for panel_name, panel in panel_payload:
            if not panel:
                continue
            output_idx = len(mosaic_pairs)
            paths = [p[0] for p in panel]
            descs = [p[1] for p in panel]
            n = len(panel)
            mosaic_path = os.path.join(
                mosaic_output_dir,
                f"{mosaic_filename_prefix}_panel_{output_idx}.png",
            )
            create_mosaic_image(
                paths,
                mosaic_path,
                header_label=f"Image {output_idx}",
            )
            positions = MOSAIC_POSITION_LABELS[n]
            layout = MOSAIC_LAYOUT_DESCRIPTIONS[n]
            desc_lines = [
                f"a {panel_name} mosaic panel containing {n} sub-image(s){layout}:"
            ]
            for j in range(n):
                desc_lines.append(f"  - {positions[j]}: {descs[j]}")
            panel_text = "\n".join(desc_lines)
            mosaic_pairs.append([mosaic_path, panel_text])
            logging.info(
                "Created budgeted mosaic panel %d (%s) with %d sub-images at %s",
                output_idx, panel_name, n, mosaic_path,
            )

        human_content = []
        for idx, (panel_path, panel_text) in enumerate(mosaic_pairs):
            human_content.append({"type": "text", "text": f"Image {idx}: {panel_text}"})
            human_content.append({"type": "image_url", "image_url": {"url": image_path_to_b64(panel_path)}})
        human_content.append({
            "type": "text",
            "text": human_prompt_template_select_reference_images.format(frame_description=frame_description),
        })

        parser = PydanticOutputParser(pydantic_object=MosaicTextPrompt)
        system_prompt = system_prompt_template_generate_mosaic_prompt
        messages = [
            SystemMessage(content=system_prompt.format(
                format_instructions=parser.get_format_instructions()
            )),
            HumanMessage(content=human_content),
        ]

        response = await (self.chat_model | parser).ainvoke(messages)
        if pool_log_path:
            self._dump_pool_log(
                pool_log_path,
                mode="budgeted_mosaic",
                round1_pool=[
                    (p, t)
                    for group_name in ("environment", "character", "noteworthy")
                    for p, t in reference_groups.get(group_name, [])
                ],
                round1_selected_indices=None,
                round2_pool=[
                    (p, t)
                    for panel in panel_groups.values()
                    for p, t in panel
                ],
                round2_selected_indices=None,
                mosaic_panels=[
                    {"panel_idx": i, "path": p[0], "text": p[1]}
                    for i, p in enumerate(mosaic_pairs)
                ],
            )
        return {
            "reference_image_path_and_text_pairs": mosaic_pairs,
            "text_prompt": response.text_prompt,
        }


    # -------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------
    @staticmethod
    def _character_subject(text: str) -> str:
        match = re.search(r"\[Character Memory[^\]]*\]\s+(.+?)\s+(front|side|back)\s+view", text)
        if match:
            return match.group(1).strip()
        return text

    @staticmethod
    def _view_score(text: str, frame_description: str) -> int:
        low = (frame_description or "").lower()
        t = (text or "").lower()

        def has_any(patterns: List[str]) -> bool:
            return any(re.search(pattern, low) for pattern in patterns)

        # Use camera/subject orientation phrases only. Plain substring checks
        # make words like "background" look like a request for a back view.
        wants_back = has_any([
            r"\bfrom\s+behind\b",
            r"\bback\s+view\b",
            r"\brear\s+view\b",
            r"\bover[-\s]?shoulder\b",
            r"\bfacing\s+away\b",
            r"\bturned\s+away\b",
            r"\bback\s+to\s+(?:the\s+)?camera\b",
        ])
        wants_side = has_any([
            r"\bside\s+view\b",
            r"\bside[-\s]?angle\b",
            r"\bprofile\b",
            r"\bin\s+profile\b",
            r"\bthree[-\s]?quarter\b",
            r"\b3/4\b",
            r"\bfacing\s+(?:left|right)\b",
        ])
        wants_front = has_any([
            r"\bfront\s+view\b",
            r"\bfacing\s+(?:the\s+)?camera\b",
            r"\btoward\s+(?:the\s+)?camera\b",
            r"\blooking\s+(?:at|toward)\s+(?:the\s+)?camera\b",
            r"\bclose[-\s]?up\b",
            r"\bportrait\b",
            r"\bface\b",
            r"\beyes?\b",
        ])

        if "back view" in t and wants_back and not wants_front:
            return 4
        if "side view" in t and wants_side:
            return 4
        if "front view" in t and wants_front:
            return 4
        if "front view" in t:
            return 3
        if "side view" in t:
            return 2
        return 1

    @classmethod
    def _pick_character_refs(
        cls,
        pairs: List[Tuple[str, str]],
        frame_description: str,
        limit: int = 4,
    ) -> List[Tuple[str, str]]:
        grouped: Dict[str, List[Tuple[str, str]]] = {}
        for pair in pairs:
            grouped.setdefault(cls._character_subject(pair[1]), []).append(pair)
        selected: List[Tuple[str, str]] = []
        for _, items in grouped.items():
            ranked = sorted(
                items,
                key=lambda item: cls._view_score(item[1], frame_description),
                reverse=True,
            )
            best = ranked[0]
            selected.append(best)

            # Add a front identity reference alongside a pose/composition view.
            # This preserves facial identity when the main view is side/back.
            if "front view" not in (best[1] or "").lower() and len(selected) < limit:
                front = next(
                    (item for item in ranked if "front view" in (item[1] or "").lower()),
                    None,
                )
                if front is not None:
                    selected.append(front)
            if len(selected) >= limit:
                break
        return selected

    @classmethod
    def _budgeted_panel_groups(
        cls,
        reference_groups: Dict[str, List[Tuple[str, str]]],
        frame_description: str,
    ) -> Dict[str, List[Tuple[str, str]]]:
        env = list(reference_groups.get("environment") or [])[:4]
        chars = cls._pick_character_refs(
            list(reference_groups.get("character") or []),
            frame_description,
            limit=4,
        )
        noteworthy = list(reference_groups.get("noteworthy") or [])[:4]
        return {
            "environment": env[:4],
            "characters": chars[:4],
            "noteworthy": noteworthy[:4],
        }

    @classmethod
    def _budgeted_selected_pairs(
        cls,
        reference_groups: Dict[str, List[Tuple[str, str]]],
        frame_description: str,
    ) -> List[Tuple[str, str]]:
        panels = cls._budgeted_panel_groups(reference_groups, frame_description)
        selected: List[Tuple[str, str]] = []
        for key in ("environment", "characters", "noteworthy"):
            selected.extend(panels.get(key, []))
        return selected[:12]

    @staticmethod
    def _dump_pool_log(
        pool_log_path: str,
        mode: str,
        round1_pool: List[Tuple[str, str]],
        round1_selected_indices: Optional[List[int]],
        round2_pool: List[Tuple[str, str]],
        round2_selected_indices: Optional[List[int]],
        mosaic_panels: Optional[List[dict]] = None,
    ) -> None:
        """Record the full candidate pool and the references included in the panels.

        The round1 and round2 fields preserve the benchmark log format.
        The budgeted selector records its final grouping in mosaic_panels.
        """
        payload = {
            "mode": mode,
            "round1_text_filter": {
                "pool_size": len(round1_pool),
                "pool": [
                    {"idx": i, "path": p, "text": t}
                    for i, (p, t) in enumerate(round1_pool)
                ],
                "selected_indices": round1_selected_indices,
            },
            "round2_multimodal": {
                "pool_size": len(round2_pool),
                "pool": [
                    {"idx": i, "path": p, "text": t}
                    for i, (p, t) in enumerate(round2_pool)
                ],
                "selected_indices": round2_selected_indices,
            },
        }
        if mosaic_panels is not None:
            payload["mosaic_panels"] = mosaic_panels
        try:
            os.makedirs(os.path.dirname(pool_log_path) or ".", exist_ok=True)
            with open(pool_log_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logging.warning(f"Failed to write candidate pool log to {pool_log_path}: {e}")
