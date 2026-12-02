"""Resolve writer evidence from a local snapshot of the training dataset."""

from __future__ import annotations

import copy
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

# These fields carry local media and evidence locations. Text, IDs and prompt
# strings must remain byte-identical for model input and token credit.
_PATH_FIELDS = {
    "source_sample_path", "capture_root", "writer_images", "case_dir", "shot_dir",
    "round_a", "memory_bank_before", "path", "image", "url", "image_path",
    "front", "side", "back", "source_frames", "reference_images",
}
_CAPTURE_DIRECTORY = "gemini35_memory_training_data_no_long_shot"
_SAMPLE_DIRECTORY = "gemini35_memory_no_long_shot_40_trainable_slim_direct_v1"


def resolve_paths(value: Any, root: Path, key: str = "", capture: Path | None = None) -> Any:
    """Expand dataset:// locations, relative file fields, and original capture paths."""
    if isinstance(value, dict):
        return {name: resolve_paths(item, root, name, capture) for name, item in value.items()}
    if isinstance(value, list):
        return [resolve_paths(item, root, key, capture) for item in value]
    if not isinstance(value, str) or not value:
        return value
    if value.startswith("dataset://"):
        return str(root / value.removeprefix("dataset://"))
    if key not in _PATH_FIELDS or value.startswith(("https://", "http://", "data:")):
        return value
    local = Path(value.removeprefix("file://"))
    # Older capture exports can contain the same capture/sample suffix under
    # multiple machine-specific paths. Resolve those against the chosen snapshot.
    if _CAPTURE_DIRECTORY in local.parts:
        index = local.parts.index(_CAPTURE_DIRECTORY)
        return str((capture or root / "captures").joinpath(*local.parts[index + 1:]))
    if _SAMPLE_DIRECTORY in local.parts:
        index = local.parts.index(_SAMPLE_DIRECTORY)
        return str((root / "samples").joinpath(*local.parts[index + 1:]))
    return str(local if local.is_absolute() else root / local)


def data_root() -> Path:
    path = os.environ.get("DATA_ROOT")
    if not path:
        raise ValueError("Set DATA_ROOT to the local dataset snapshot directory.")
    return Path(path).expanduser().resolve()


@lru_cache(maxsize=64)
def _sample(sample_path: str, capture_root: str, root: Path) -> dict[str, Any]:
    raw = json.loads(Path(sample_path).read_text(encoding="utf-8"))
    policy_fields = (
        "id", "task", "split", "case_name", "shot_idx", "round_label", "compact_mode",
        "model_input", "current_shot_context", "state_maps", "story_context",
        "pre_shot_memory_bank", "source_paths",
    )
    return resolve_paths(
        {key: raw[key] for key in policy_fields if key in raw},
        root, capture=Path(capture_root),
    )


def resolved_runtime_sample(sample_path: str, capture_root: str) -> dict[str, Any]:
    """Return independent policy context for a rollout; exclude teacher-only labels."""
    return copy.deepcopy(_sample(sample_path, capture_root, data_root()))
