"""Summarize one or more completed retriever fixed-seed dev conditions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ..contracts import CATEGORIES


def _rows(root: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in sorted(root.glob("groups_shard_*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def summarize_condition(
    root: Path, *, expected_group_count: int = 44,
) -> dict[str, Any]:
    rows = _rows(root)
    if (
        len(rows) != expected_group_count
        or len({row["sample_id"] for row in rows}) != expected_group_count
    ):
        raise RuntimeError(
            f"{root}: expected {expected_group_count} unique groups, got {len(rows)}"
        )
    rollouts = [rollout for row in rows for rollout in row["rollouts"]]
    if len(rollouts) != expected_group_count * 8:
        raise RuntimeError(
            f"formal condition must contain {expected_group_count}*8 rollouts"
        )
    stats: Counter[str] = Counter()
    for rollout in rollouts:
        stats["schema_valid"] += int(rollout["schema_valid"])
        stats["full_reward"] += float(rollout["full_reward"])
        stats["reward_sum"] += float(rollout["scalar_reward"])
        for category in CATEGORIES:
            for layer in ("gate", "payload"):
                if rollout["layer_valid_masks"][category][layer]:
                    stats[f"{category}.{layer}.count"] += 1
                    stats[f"{category}.{layer}.success"] += int(
                        rollout["layer_rewards"][category][layer] == 1.0
                    )
    count = len(rollouts)
    return {
        "condition": root.name,
        "group_count": len(rows),
        "rollout_count": count,
        "reward": stats["reward_sum"] / count,
        "full_reward_rate": stats["full_reward"] / count,
        "schema_valid_rate": stats["schema_valid"] / count,
        "unit_success_rates": {
            category: {
                layer: (
                    stats[f"{category}.{layer}.success"]
                    / stats[f"{category}.{layer}.count"]
                    if stats[f"{category}.{layer}.count"] else None
                )
                for layer in ("gate", "payload")
            } for category in CATEGORIES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--expected-group-count", type=int, default=44)
    args = parser.parse_args()
    summaries = [
        summarize_condition(path, expected_group_count=args.expected_group_count)
        for path in sorted(args.root.iterdir())
        if path.is_dir() and any(path.glob("_SHARD_SUCCESS_*"))
    ]
    if not summaries:
        raise ValueError(f"No completed evaluation shards under {args.root}")
    payload = {"conditions": summaries}
    (args.root / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
