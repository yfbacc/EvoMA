"""System prompts for Agentic Memory fixed-slot inference."""

from agentic_memory.prompts.common import (
    COMPACT_MEMORY_GATE_PROMPT,
)
from agentic_memory.prompts.slim import (
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT,
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_VERIFIER_PROMPT,
    TRAINABLE_SLIM_DIRECT_RETRIEVER_PROMPT,
)
from agentic_memory.prompts.renderers import (
    _apply_interactive_edit_prompt_policy,
    _apply_interactive_writer_edit_prompt_policy,
    _apply_interactive_story_context_prompt_policy,
    _apply_long_shot_prompt_policy,
)

__all__ = [
    "COMPACT_MEMORY_GATE_PROMPT",
    "TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT",
    "TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_VERIFIER_PROMPT",
    "TRAINABLE_SLIM_DIRECT_RETRIEVER_PROMPT",
    "_apply_interactive_edit_prompt_policy",
    "_apply_interactive_writer_edit_prompt_policy",
    "_apply_interactive_story_context_prompt_policy",
    "_apply_long_shot_prompt_policy",
]
