"""Check paired development evaluation records and audit metadata."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any

from training.shared.identifiers import training_fields
from .dev_metrics import _canonicalize, _latest_groups


CONTRACT_KEYS = (
    "evaluation_contract", "seed", "sample_seed_policy", "sample_count",
    "rollout_n", "temperature", "top_p", "writer_max_tokens",
    "dev_jsonl_sha256", "teacher_jsonl_sha256", "judge_protocol",
    "judge_model", "judge_system_prompt_sha256", "retriever", "reward",
)


def _load_condition(
    directory: Path, *, cache_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], int]:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    metadata = training_fields(metadata)
    missing = [
        index for index in range(int(metadata["shard_count"]))
        if not (directory / f"_SHARD_SUCCESS_{index}").is_file()
    ]
    if missing:
        raise RuntimeError(f"{directory.name} is missing shards {missing}")
    groups = _latest_groups(directory)
    if len(groups) != int(metadata["sample_count"]):
        raise RuntimeError(
            f"{directory.name} has {len(groups)} groups; "
            f"expected {metadata['sample_count']}"
        )
    clean: dict[str, dict[str, Any]] = {}
    changed = 0
    for sample_id, group in groups.items():
        trajectories = []
        for row in group["trajectories"]:
            value, did_change = _canonicalize(
                row, model=metadata["judge_model"], cache_dir=cache_dir
            )
            changed += int(did_change)
            trajectories.append(value)
        clean[sample_id] = {**group, "trajectories": trajectories}
    return metadata, clean, changed
