"""LLM-based video prompt safety rewriter for provider retry paths."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from agentic_memory.utils import vlm_invoke_with_retry


logger = logging.getLogger(__name__)


VIDEO_PROMPT_SAFETY_REWRITE_SYSTEM_PROMPT = """\
[Role]
You are a cinematic video prompt rewriter for a long-form video generation
pipeline. A video provider has rejected a prompt during a safety or risk-control
review. Your job is to rewrite the prompt so it is more likely to pass provider
review while preserving the same story beat, character identity, object
continuity, camera plan, and visual style.

[Task]
Rewrite one video generation prompt. Keep the intended action and continuity
clear, but express sensitive or easily misunderstood material with restrained,
provider-safe cinematic language.

[Input]
You will receive:
- The original video prompt.
- Optional provider feedback or error text.

[Output]
Return JSON only:
{
  "rewritten_prompt": "<one complete video prompt>",
  "reason": "<brief note on what was made safer>"
}

[Guidelines]
- Preserve the original narrative event, important objects, visible characters,
  setting, style, camera movement, and temporal progression.
- Keep concrete visual direction. Do not replace the shot with vague safety
  disclaimers, moral commentary, or a summary of what should be avoided.
- Use provider-safe visual language for sensitive scenes. Prefer cinematic
  staging such as posture, framing, lighting, costume or suit coverage,
  environmental occlusion, symbolic action, atmosphere, equipment, fabric,
  armor, robe, blanket, water, smoke, shadows, reflections, or off-screen sound
  when those devices preserve the same story meaning.
- When the source includes danger, impact, fear, illness, injury, vulnerability,
  body exposure, transformation, medical care, conflict, or physical strain,
  keep the beat understandable but avoid explicit nudity, sexualized framing,
  exposed intimate body detail, graphic injury, gore, blood, body-fluid
  emphasis, cruelty, or sensational suffering.
- Do NOT erase key story actions. If an object changes state, a character
  performs a task, a vehicle moves, a door opens, a spell activates, a storm
  enters a room, or a clue is revealed, keep that event in the rewritten prompt.
- Do NOT add new characters, new props, new locations, new outcomes, or new
  emotional meaning that was not present in the original prompt.
- Do NOT overfit to specific words or a single scene. Rewrite by considering
  the general visual risk: whether the provider could misread the prompt as
  explicit, graphic, sexualized, exploitative, or unsafe.
- Do NOT mention policy, censorship, risk control, the provider, or the rewrite
  process inside rewritten_prompt.

[Examples]
Original: A wounded explorer stumbles through a cave, blood covering his arm,
then collapses beside the torch.
Rewrite: A weary explorer staggers through the cave with one arm held close,
his torn sleeve and unsteady posture showing recent hardship as he lowers
himself beside the torch.

Original: The android's body splits open as wires spill out during the repair.
Rewrite: The android's outer service panel opens under the technician's tools,
revealing layered mechanical components and glowing diagnostic lines as the
repair begins.

Original: The character tears off soaked clothing while struggling in the water.
Rewrite: The character struggles through the water as heavy fabric and gear
drag at their movement, with bubbles, cropped framing, and rippling light
keeping the moment dramatic and non-explicit.
"""


VIDEO_PROMPT_SAFETY_REWRITE_USER_PROMPT = """\
<ORIGINAL_VIDEO_PROMPT>
{original_prompt}
</ORIGINAL_VIDEO_PROMPT>

{provider_feedback_block}

Rewrite the video prompt for a safer retry.
"""


def _provider_feedback_input_block(provider_feedback: Optional[str]) -> str:
    feedback = (provider_feedback or "").strip()
    if not feedback:
        return ""
    return (
        "<PROVIDER_FEEDBACK>\n"
        f"{feedback}\n"
        "</PROVIDER_FEEDBACK>"
    )


def _strip_fences(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
    if raw.endswith("```"):
        raw = raw[: raw.rfind("```")]
    return raw.strip()


def _parse_rewrite_response(raw: str) -> Dict[str, Any]:
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except Exception:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise
        data = json.loads(raw[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("video prompt safety rewrite response must be a JSON object")
    return data


class VideoPromptSafetyRewriter:
    """Rewrite provider-rejected video prompts using the chat model."""

    def __init__(self, chat_model):
        self.chat_model = chat_model

    async def rewrite_for_provider_retry(
        self,
        original_prompt: str,
        provider_feedback: Optional[str] = None,
    ) -> str:
        """Return a safer retry prompt, or the original prompt if rewriting fails."""

        user_prompt = VIDEO_PROMPT_SAFETY_REWRITE_USER_PROMPT.format(
            original_prompt=original_prompt or "",
            provider_feedback_block=_provider_feedback_input_block(
                provider_feedback,
            ),
        )
        try:
            system_prompt = VIDEO_PROMPT_SAFETY_REWRITE_SYSTEM_PROMPT
            response = await vlm_invoke_with_retry(
                self.chat_model,
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt),
                ],
                max_attempts=2,
                min_wait=2,
                max_wait=8,
                label="Video prompt safety rewrite",
                timeout=90,
            )
            raw = response if isinstance(response, str) else response.content
            data = _parse_rewrite_response(str(raw or ""))
            rewritten = str(data.get("rewritten_prompt") or "").strip()
            if not rewritten:
                raise ValueError("rewritten_prompt is empty")
            return rewritten
        except Exception as exc:
            logger.warning(
                "Failed to rewrite video prompt for provider retry; using original prompt: %s",
                exc,
            )
            return original_prompt
