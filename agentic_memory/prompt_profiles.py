"""Validate the policy name in saved fixed-slot configurations."""

from typing import Any

from agentic_memory.prompts.slim import (
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT,
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_VERIFIER_PROMPT,
    TRAINABLE_SLIM_DIRECT_RETRIEVER_PROMPT,
)


TRAINABLE_SLIM_DIRECT_FIXED_SLOTS = "trainable_slim_direct_fixed_slots"


def normalize_memory_update_pipeline(value: Any) -> str:
    """Accept existing fixed-slot configurations and reject incompatible policies."""
    if value and str(value).strip().lower() != TRAINABLE_SLIM_DIRECT_FIXED_SLOTS:
        raise ValueError(f"Only {TRAINABLE_SLIM_DIRECT_FIXED_SLOTS!r} is supported, got {value!r}")
    return TRAINABLE_SLIM_DIRECT_FIXED_SLOTS


__all__ = [
    "TRAINABLE_SLIM_DIRECT_FIXED_SLOTS",
    "TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT",
    "TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_VERIFIER_PROMPT",
    "TRAINABLE_SLIM_DIRECT_RETRIEVER_PROMPT",
    "normalize_memory_update_pipeline",
]
