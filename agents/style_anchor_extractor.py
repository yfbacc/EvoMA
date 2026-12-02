"""
Style Anchor Extractor (Section 3.2).

Analyses user-provided style description + script to produce initial
StyleMemoryEntry objects for the Style Memory store.
"""

import json
import logging
from typing import List

from interfaces.agentic_memory import StyleMemoryEntry

logger = logging.getLogger(__name__)

STYLE_ANCHOR_SYSTEM_PROMPT = """\
You are a cinematic visual-style analyst. Given a user's style description and
a full screenplay, extract visual style anchors for a video production.

Your tasks:
1. Identify the global style — the baseline visual tone of the entire video
   (color palette, lighting, texture).
2. Detect any segment-level style shifts in the script (e.g. realism →
   flashback soft-focus, day → dream overexposure).  For each shift, produce a
   separate style anchor with the shot range it covers.

Return a JSON array of style anchors.  Each anchor:
{
    "style_label": "<human-readable label>",
    "color_palette": "<warm / cool / neutral + detail>",
    "lighting_convention": "<natural / studio / neon / …>",
    "texture_style": "<photorealistic / cartoon / oil-paint / …>",
    "is_global": true | false,
    "active_shot_range": null | [start_shot, end_shot]
}

Rules:
- There must be at least one global anchor (is_global=true, active_shot_range=null).
- If no segment shifts are detected, return only the global anchor.
- Respond with only the JSON array, no extra text.
"""

INTERACTIVE_STYLE_ANCHOR_SYSTEM_PROMPT = STYLE_ANCHOR_SYSTEM_PROMPT.replace(
    "a full screenplay, extract visual style anchors for a video production.",
    "the currently available screenplay context, extract visual style anchors for a video production.",
).replace(
    "- If no segment shifts are detected, return only the global anchor.",
    "- If no segment shifts are detected, return only the global anchor.\n"
    "- The screenplay context may contain only the opening available material, "
    "not necessarily the full story. Do NOT infer future segment-level style "
    "shifts or future visual states beyond the provided text.",
)

STYLE_ANCHOR_USER_PROMPT = """\
## User Style Description
{style}

## Full Script
{script}

Please extract the visual style anchors.
"""

INTERACTIVE_STYLE_ANCHOR_USER_PROMPT = STYLE_ANCHOR_USER_PROMPT.replace(
    "## Full Script",
    "## Script Context",
)


class StyleAnchorExtractor:
    """Extracts style anchors from user style + script (Section 3.2)."""

    def __init__(self, chat_model):
        self.chat_model = chat_model

    @staticmethod
    def _default_anchor(style: str) -> dict:
        return {
            "style_label": style or "default",
            "color_palette": "neutral",
            "lighting_convention": "natural",
            "texture_style": "photorealistic",
            "is_global": True,
            "active_shot_range": None,
        }

    async def extract_style_anchors(
        self,
        style: str,
        script: str,
        interactive_benchmark_generation: bool = False,
    ) -> List[StyleMemoryEntry]:
        """Return a list of StyleMemoryEntry ready for the Style Memory store."""

        user_prompt_template = (
            INTERACTIVE_STYLE_ANCHOR_USER_PROMPT
            if interactive_benchmark_generation
            else STYLE_ANCHOR_USER_PROMPT
        )
        user_prompt = user_prompt_template.format(style=style, script=script)

        anchors = None
        try:
            response = await self.chat_model.ainvoke([
                {
                    "role": "system",
                    "content": (
                        INTERACTIVE_STYLE_ANCHOR_SYSTEM_PROMPT
                        if interactive_benchmark_generation
                        else STYLE_ANCHOR_SYSTEM_PROMPT
                    ),
                },
                {"role": "user", "content": user_prompt},
            ])
            raw = response if isinstance(response, str) else response.content
            raw = str(raw or "").strip()
        except Exception as exc:
            logger.warning(
                "Failed to invoke style anchor extractor, using default global style: %s",
                exc,
            )
            raw = ""
            anchors = [self._default_anchor(style)]

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1]
            if raw.endswith("```"):
                raw = raw[: raw.rfind("```")]
            raw = raw.strip()

        if anchors is None:
            try:
                anchors = json.loads(raw)
                if not isinstance(anchors, list) or not anchors:
                    raise ValueError("style anchor response must be a non-empty JSON array")
            except (json.JSONDecodeError, ValueError):
                logger.warning("Failed to parse style anchors JSON, using default global style.")
                anchors = [self._default_anchor(style)]

        entries: List[StyleMemoryEntry] = []
        for i, anchor in enumerate(anchors):
            shot_range = anchor.get("active_shot_range")
            if shot_range and isinstance(shot_range, list) and len(shot_range) == 2:
                shot_range = tuple(shot_range)
            else:
                shot_range = None

            if not isinstance(anchor, dict):
                continue
            style_label = str(anchor.get("style_label") or style or "default")
            entry = StyleMemoryEntry(
                entry_id=f"style_{style_label.replace(' ', '_')}",
                name=style_label,
                version=0,
                status="active",
                created_at_shot=0,
                updated_at_shot=0,
                description=f"Style: {style_label} — {anchor.get('color_palette', '')}",
                style_label=style_label,
                color_palette=anchor.get("color_palette", ""),
                lighting_convention=anchor.get("lighting_convention", ""),
                texture_style=anchor.get("texture_style", ""),
                active_shot_range=shot_range,
                is_global=anchor.get("is_global", False),
                reasoning="Extracted at initialisation by StyleAnchorExtractor",
            )
            entries.append(entry)

        # Ensure at least one global style
        if not entries:
            anchor = self._default_anchor(style)
            style_label = str(anchor["style_label"])
            entries.append(StyleMemoryEntry(
                entry_id=f"style_{style_label.replace(' ', '_')}",
                name=style_label,
                version=0,
                status="active",
                created_at_shot=0,
                updated_at_shot=0,
                description=f"Style: {style_label} — {anchor.get('color_palette', '')}",
                style_label=style_label,
                color_palette=anchor.get("color_palette", ""),
                lighting_convention=anchor.get("lighting_convention", ""),
                texture_style=anchor.get("texture_style", ""),
                active_shot_range=None,
                is_global=True,
                reasoning="Default style anchor after StyleAnchorExtractor fallback",
            ))
        if not any(e.is_global for e in entries):
            entries[0].is_global = True
            entries[0].active_shot_range = None

        return entries
