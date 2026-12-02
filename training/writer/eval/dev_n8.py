"""Fixed-seed N=8 dev evaluation with the fixed-slot semantic reward."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from training.shared.identifiers import DEV_CONTRACT, DEV_REWARD, training_fields
from training.writer.judge.client import QwenClient
from training.shared.actor import (
    TransformersSegmentActor,
)

from ..contracts import PolicyLimits
from ..data.rows import load_jsonl, sanitize_row
from ..data.teacher import load_teacher_reference_map
from ..judge.evaluator import TeacherReferenceEvaluator
from ..judge.semantic_protocol import (
    ENDPOINT,
    EXPECTED_SYSTEM_PROMPT_SHA256,
    MODEL,
    PROTOCOL_VERSION,
    assert_frozen_prompt,
)
from ..runtime.trajectory import TrajectoryResult, execute_group


ROLLOUT_N = 8
TEMPERATURE = 1.0
TOP_P = 0.95
EXPECTED_DEV_ROWS = 31


class ConditionActor(TransformersSegmentActor):
    """Use the adapter for trained writer and disable it for raw base."""

    def __init__(self, *args: Any, adapter_enabled: bool, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.adapter_enabled = adapter_enabled

    def _generate_sync(
        self,
        messages: Sequence[Mapping[str, Any]],
        stage: str,
        max_new_tokens: int,
    ) -> str:
        if self.adapter_enabled:
            return super()._generate_sync(messages, stage, max_new_tokens)
        with self.module.disable_adapter():
            return super()._generate_sync(messages, stage, max_new_tokens)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(dict(value), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o660)
    try:
        os.write(
            descriptor,
            (json.dumps(dict(value), ensure_ascii=False) + "\n").encode("utf-8"),
        )
    finally:
        os.close(descriptor)


def _sample_seed(seed: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def _latest_groups(path: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return latest
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                latest[str(row["sample_id"])] = row
    return latest


def _trajectory_record(result: TrajectoryResult) -> dict[str, Any]:
    return {
        "rollout": result.rollout_index,
        "sample_id": result.sample_id,
        "sample_kind": result.sample_kind,
        "teacher_update_mask": result.active_category_mask,
        "slot_supervision_mask": result.slot_supervision_mask,
        "slot_decisions": result.slot_decisions,
        "layer_rewards": result.layer_rewards,
        "layer_valid_masks": result.layer_valid_masks,
        "raw_write_mutation_mask": result.raw_write_mutation_mask,
        "executed_mutation_mask": result.executed_mutation_mask,
        "duplicate_state_description_mask": (
            result.duplicate_state_description_mask
        ),
        "duplicate_state_description_provenance": (
            result.duplicate_state_description_provenance
        ),
        "action_linked_reference_mask": result.action_linked_reference_mask,
        "action_linked_provenance": result.action_linked_provenance,
        "scores": result.scores.as_dict(),
        "constraints": result.constraints.as_dict(),
        "policy_invalid_reason": result.policy_invalid_reason,
        "infrastructure_error": result.infrastructure_error,
        "writer_text": result.writer_text,
        "writer_outcome": result.writer_outcome,
        "executed_actions": result.executed_actions,
        "selected_references": result.selected_references,
        "judge": result.judge,
        "downstream_source_rollout": result.downstream_source_rollout,
        "shared_no_action": result.shared_no_action,
    }


def _complete_group(row: Mapping[str, Any]) -> bool:
    trajectories = list(row.get("trajectories") or [])
    return (
        len(trajectories) == ROLLOUT_N
        and {int(item.get("rollout", -1)) for item in trajectories}
        == set(range(ROLLOUT_N))
        and not any(item.get("infrastructure_error") for item in trajectories)
        and all(float((item.get("scores") or {}).get("outcome_mask", 0.0)) == 1.0
                for item in trajectories)
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--teacher-jsonl", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--writer-max-tokens", type=int, default=1536)
    parser.add_argument("--judge-concurrency", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    assert_frozen_prompt()
    if not re.fullmatch(r"(?:raw|step_[1-9][0-9]*)", args.condition):
        raise ValueError(f"invalid evaluation condition: {args.condition}")
    if args.dev_jsonl.name != "dev.jsonl" or args.teacher_jsonl.name != "dev.jsonl":
        raise ValueError("the fixed comparison accepts dev.jsonl only")
    if "test" in str(args.dev_jsonl).lower() or "test" in str(args.teacher_jsonl).lower():
        raise ValueError("test data is forbidden")
    for required in (
        args.adapter_path / "_SUCCESS",
        args.adapter_path / "adapter_model.safetensors",
        args.adapter_path / "trainer_state.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    if torch.cuda.device_count() != 1:
        raise ValueError(f"one condition requires one visible GPU, got {torch.cuda.device_count()}")
    if args.shard_count <= 0 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid dev shard index/count")

    rows = [sanitize_row(row) for row in load_jsonl(args.dev_jsonl)]
    if len(rows) != EXPECTED_DEV_ROWS:
        raise ValueError(f"expected {EXPECTED_DEV_ROWS} dev rows, got {len(rows)}")
    teacher_map = load_teacher_reference_map(args.teacher_jsonl, policy_rows=rows)
    trainer_state = json.loads(
        (args.adapter_path / "trainer_state.json").read_text(encoding="utf-8")
    )
    if args.condition != "raw":
        expected_step = int(args.condition.removeprefix("step_"))
        if int(trainer_state.get("rollout_step", -1)) != expected_step:
            raise ValueError(
                f"condition {args.condition} does not match adapter rollout step "
                f"{trainer_state.get('rollout_step')}"
            )
    metadata = {
        "schema_version": 1,
        "evaluation_contract": DEV_CONTRACT,
        "split": "dev",
        "test_split_evaluated": False,
        "condition": args.condition,
        "seed": args.seed,
        "sample_seed_policy": "sha256(seed:sample_id) reset before each N=8 group",
        "sample_count": len(rows),
        "shard_count": args.shard_count,
        "rollout_n": ROLLOUT_N,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "writer_max_tokens": args.writer_max_tokens,
        "dev_jsonl": str(args.dev_jsonl.resolve()),
        "dev_jsonl_sha256": _sha256(args.dev_jsonl),
        "teacher_jsonl": str(args.teacher_jsonl.resolve()),
        "teacher_jsonl_sha256": _sha256(args.teacher_jsonl),
        "base_model_path": str(args.base_model_path.resolve()),
        "adapter_path": str(args.adapter_path.resolve()),
        "adapter_step": trainer_state.get("rollout_step"),
        "adapter_sha256": _sha256(args.adapter_path / "adapter_model.safetensors"),
        "adapter_enabled_for_writer": args.condition != "raw",
        "retriever": "trainable_slim_direct_fixed_slots_raw_base_greedy_adapter_disabled",
        "judge_protocol": PROTOCOL_VERSION,
        "judge_model": os.getenv("QWEN_JUDGE_MODEL", MODEL),
        "judge_system_prompt_sha256": EXPECTED_SYSTEM_PROMPT_SHA256,
        "reward": DEV_REWARD,
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.run_dir / "metadata.json"
    if metadata_path.is_file():
        if training_fields(json.loads(metadata_path.read_text(encoding="utf-8"))) != metadata:
            raise RuntimeError("refusing to mix a different dev evaluation contract")
    else:
        _atomic_json(metadata_path, metadata)

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    processor = AutoProcessor.from_pretrained(str(args.base_model_path))
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.base_model_path), torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to(device)
    model = PeftModel.from_pretrained(base, str(args.adapter_path), is_trainable=False)
    model.eval()
    wrapper = SimpleNamespace(module=model)

    client = QwenClient(
        api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        endpoint=os.getenv("QWEN_JUDGE_ENDPOINT", ENDPOINT),
        model=os.getenv("QWEN_JUDGE_MODEL", MODEL),
        ledger_path=args.run_dir / "logs/qwen_usage.jsonl",
        cache_dir=Path(os.environ["QWEN_JUDGE_CACHE_DIR"]),
        timeout_seconds=float(os.getenv("QWEN_JUDGE_TIMEOUT_SECONDS", "600")),
        max_attempts=int(os.getenv("QWEN_JUDGE_NETWORK_ATTEMPTS", "3")),
    )
    evaluator = TeacherReferenceEvaluator(client, max_concurrency=args.judge_concurrency)
    records_path = args.run_dir / f"groups_shard_{args.shard_index}.jsonl"
    latest = _latest_groups(records_path)

    assigned = [
        (row_index, row) for row_index, row in enumerate(rows)
        if row_index % args.shard_count == args.shard_index
    ]
    for row_index, row in assigned:
        sample_id = str(row["sample_id"])
        if sample_id in latest and _complete_group(latest[sample_id]):
            continue
        group_seed = _sample_seed(args.seed, sample_id)
        random.seed(group_seed)
        torch.manual_seed(group_seed)
        torch.cuda.manual_seed_all(group_seed)
        generation_lock = asyncio.Lock()
        actors = []
        for _ in range(ROLLOUT_N):
            actor = ConditionActor(
                model=wrapper, processor=processor, device=device,
                do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
                adapter_enabled=args.condition != "raw",
            )
            actor._lock = generation_lock
            actors.append(actor)
        results = asyncio.run(execute_group(
            row, actors, evaluator=evaluator,
            teacher_feature_set=teacher_map[sample_id],
            limits=PolicyLimits(),
            workspace_root=args.run_dir / f"candidate_workspaces/row_{row_index:03d}",
            context={
                "phase": "dev_n8", "condition": args.condition,
                "row_index": row_index, "sample_id": sample_id,
            },
            writer_max_tokens=args.writer_max_tokens,
        ))
        group = {
            "condition": args.condition,
            "sample_id": sample_id,
            "row_index": row_index,
            "sample_seed": group_seed,
            "trajectories": [_trajectory_record(result) for result in results],
        }
        _append_jsonl(records_path, group)
        latest[sample_id] = group

    ordered = [latest[str(row["sample_id"])] for _, row in assigned]
    incomplete = [row["sample_id"] for row in ordered if not _complete_group(row)]
    if incomplete:
        raise RuntimeError(f"incomplete dev groups: {incomplete}")
    _atomic_json(args.run_dir / "completion.json", {
        "condition": args.condition,
        "expected_total_group_count": len(rows),
        "shard_count": args.shard_count,
        "infrastructure_error_count": 0,
    })
    (args.run_dir / f"_SHARD_SUCCESS_{args.shard_index}").write_text(
        f"groups={len(ordered)}\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
