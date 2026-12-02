"""Data and text shared by the two policy stages."""


from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any



@dataclass
class PolicySegment:
    stage: str
    messages: list[dict[str, Any]]
    response_text: str
    response_ids: list[int]
    prompt_token_count: int
    image_paths: list[str] = field(default_factory=list)


def _style_text(manager: Any) -> str:
    parts = []
    for entry in manager.style_memory:
        if entry.status != "active":
            continue
        parts.append(
            f"{entry.style_label}; palette={entry.color_palette}; "
            f"lighting={entry.lighting_convention}; texture={entry.texture_style}"
        )
    return "\n".join(parts)
