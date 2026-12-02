"""Aggregate fixed-seed development rewards and paired differences."""

from __future__ import annotations
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence
from training.writer.judge.client import QwenClient
from ..contracts import JUDGED_CATEGORIES, balanced_scalar_reward, tiered_category_rewards
from ..judge.semantic_protocol import MAX_COMPLETION_TOKENS, SYSTEM_PROMPT, request_content, validate_category_response


def _latest_groups(directory: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    owners: dict[str, Path] = {}
    for path in sorted(directory.glob("groups_shard_*.jsonl")):
        shard_latest: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                shard_latest[str(row["sample_id"])] = row
        for sample_id, row in shard_latest.items():
            if sample_id in owners:
                raise RuntimeError(
                    f"sample {sample_id} occurs in both {owners[sample_id]} and {path}"
                )
            owners[sample_id] = path
            latest[sample_id] = row
    return latest


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _cache_key(model: str, payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(QwenClient._cache_bytes(
        model=model,
        system_prompt=SYSTEM_PROMPT,
        content=request_content(payload),
        max_output_tokens=MAX_COMPLETION_TOKENS,
    )).hexdigest()


def _canonicalize(
    trajectory: Mapping[str, Any], *, model: str, cache_dir: Path
) -> tuple[dict[str, Any], bool]:
    value = copy.deepcopy(dict(trajectory))
    judge = value.get("judge") or {}
    payloads = judge.get("payload") or {}
    if not payloads:
        return value, False
    response: dict[str, Any] = {}
    for category in JUDGED_CATEGORIES:
        key = _cache_key(model, payloads[category])
        path = cache_dir / key[:2] / f"{key}.json"
        # Schema-repair calls intentionally use an augmented request and thus a
        # different cache key. The first key may contain the invalid response
        # that triggered repair; in that case retain the final validated
        # response recorded in the trajectory.
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            cached = json.loads(path.read_text(encoding="utf-8"))
            response[category] = validate_category_response(cached["response"])
        except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            response[category] = validate_category_response(
                (judge.get("response") or {})[category]
            )
    judge_binary = {
        category: float(response[category]["match"] == "YES")
        for category in JUDGED_CATEGORIES
    }
    scores = value["scores"]
    category_reward, category_valid = tiered_category_rewards(
        teacher_mask=value["teacher_update_mask"],
        judge_rewards=judge_binary,
        executed_mask=value["executed_mutation_mask"],
        action_linked_mask=value["action_linked_reference_mask"],
        duplicate_description_mask=value["duplicate_state_description_mask"],
        policy_valid=bool(scores["policy_valid"]),
        update_judge_available=bool(scores["outcome_mask"]),
    )
    scalar, scalar_valid = balanced_scalar_reward(
        category_rewards=category_reward,
        teacher_mask=value["teacher_update_mask"],
        category_valid_masks=category_valid,
    )
    before = (
        float(scores["reward"]),
        *(float(scores[category]) for category in JUDGED_CATEGORIES),
    )
    scores.update({
        "reward": scalar,
        "full_reward": float(
            bool(scalar_valid) and all(category_reward[c] == 1.0 for c in JUDGED_CATEGORIES)
        ),
        **category_reward,
        **{f"judge_{category}": judge_binary[category] for category in JUDGED_CATEGORIES},
    })
    value["judge"]["response"] = response
    after = (
        float(scores["reward"]),
        *(float(scores[category]) for category in JUDGED_CATEGORIES),
    )
    return value, before != after


def _exact(row: Mapping[str, Any], field: str, category: str | None = None) -> float:
    categories = (category,) if category else JUDGED_CATEGORIES
    return float(all(
        int(row[field][name]) == int(row["teacher_update_mask"][name])
        for name in categories
    ))


def _sample_metrics(trajectories: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    return {
        "reward": _mean([float(row["scores"]["reward"]) for row in trajectories]),
        "full_reward": _mean([float(row["scores"]["full_reward"]) for row in trajectories]),
        "raw_exact": _mean([_exact(row, "raw_write_mutation_mask") for row in trajectories]),
        "executed_exact": _mean([_exact(row, "executed_mutation_mask") for row in trajectories]),
    }


def _condition_summary(groups: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    trajectories = [row for group in groups.values() for row in group["trajectories"]]
    samples = {sample_id: _sample_metrics(group["trajectories"]) for sample_id, group in groups.items()}
    summary: dict[str, Any] = {
        "sample_count": len(groups),
        "trajectory_count": len(trajectories),
        "reward": _mean([float(row["scores"]["reward"]) for row in trajectories]),
        "full_reward": _mean([float(row["scores"]["full_reward"]) for row in trajectories]),
        "raw_writer_exact": _mean([_exact(row, "raw_write_mutation_mask") for row in trajectories]),
        "executed_exact": _mean([_exact(row, "executed_mutation_mask") for row in trajectories]),
        "policy_valid": _mean([float(row["scores"]["policy_valid"]) for row in trajectories]),
        "signal_group_count": sum(
            len({round(float(row["scores"]["reward"]), 10) for row in group["trajectories"]}) > 1
            for group in groups.values()
        ),
        "raw_operation_diverse_group_count": sum(
            len({tuple(int(row["raw_write_mutation_mask"][c]) for c in JUDGED_CATEGORIES)
                 for row in group["trajectories"]}) > 1
            for group in groups.values()
        ),
        "executed_operation_diverse_group_count": sum(
            len({tuple(int(row["executed_mutation_mask"][c]) for c in JUDGED_CATEGORIES)
                 for row in group["trajectories"]}) > 1
            for group in groups.values()
        ),
    }
    categories: dict[str, Any] = {}
    for category in JUDGED_CATEGORIES:
        item: dict[str, Any] = {
            "signed_reward": _mean([float(row["scores"][category]) for row in trajectories]),
            "judge_yes": _mean([float(row["scores"][f"judge_{category}"]) for row in trajectories]),
            "raw_exact": _mean([_exact(row, "raw_write_mutation_mask", category) for row in trajectories]),
            "executed_exact": _mean([_exact(row, "executed_mutation_mask", category) for row in trajectories]),
        }
        for label, target in (("update", 1), ("preservation", 0)):
            selected = [row for row in trajectories if int(row["teacher_update_mask"][category]) == target]
            item[label] = {
                "trajectory_count": len(selected),
                "signed_reward": _mean([float(row["scores"][category]) for row in selected]),
                "raw_exact": _mean([_exact(row, "raw_write_mutation_mask", category) for row in selected]),
                "executed_exact": _mean([_exact(row, "executed_mutation_mask", category) for row in selected]),
            }
        categories[category] = item
    summary["categories"] = categories
    summary["sample_metrics"] = samples
    return summary


def _bootstrap(values: Sequence[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    means = sorted(_mean([rng.choice(values) for _ in values]) for _ in range(10000))
    return [means[249], means[9749]]


def _paired(
    reference: Mapping[str, Mapping[str, float]],
    candidate: Mapping[str, Mapping[str, float]], *, seed: int,
) -> dict[str, Any]:
    ids = sorted(set(reference) & set(candidate))
    result: dict[str, Any] = {"sample_count": len(ids)}
    for offset, metric in enumerate(("reward", "full_reward", "raw_exact", "executed_exact")):
        deltas = [candidate[sid][metric] - reference[sid][metric] for sid in ids]
        result[metric] = {
            "reference": _mean([reference[sid][metric] for sid in ids]),
            "candidate": _mean([candidate[sid][metric] for sid in ids]),
            "delta": _mean(deltas),
            "bootstrap_95_ci": _bootstrap(deltas, seed + offset),
            "better_tied_worse": [
                sum(delta > 0 for delta in deltas),
                sum(delta == 0 for delta in deltas),
                sum(delta < 0 for delta in deltas),
            ],
        }
    return result
