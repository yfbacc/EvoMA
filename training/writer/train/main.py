"""EvoMA writer GRPO training with the Qwen3-VL-8B backbone."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import random
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from utils.role_names import role_fields
from training.shared.identifiers import PAPER_WRITER_CONTRACT, training_fields
from training.writer.judge.client import QwenClient
from training.shared.actor import TransformersSegmentActor
from training.shared.actor import _write_jsonl
from training.shared.adapters import (
    _adapter_audit_logits,
    _verify_new_adapter,
)

from ..contracts import (
    ALLOWED_LEARNING_RATES,
    ALLOWED_WORLD_SIZES,
    DYNAMIC_CANDIDATE_GROUPS_PER_RANK,
    DYNAMIC_CANDIDATE_GROUPS_TOTAL,
    KL_COEFFICIENT,
    POLICY_UPDATE_EPOCHS,
    PROMPT_BATCH_SIZE,
    REWARD_VERSION,
    ROLLOUT_N,
    ROLLOUT_STEPS,
    SAVE_FREQUENCY,
    TRAINING_CONTRACT_VERSION,
    TRAIN_ROWS,
    LEARNING_RATE,
    JUDGED_CATEGORIES,
    MUTATION_CATEGORY_WEIGHTS,
    PolicyLimits,
    PRESERVATION_CATEGORY_WEIGHTS,
    LAYERS,
    category_objective_masses,
    required_update_primary_components,
    two_layer_group_advantages,
)
from ..data.rows import load_jsonl, sanitize_row
from ..data.sampler import build_rollout_schedule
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
from .checkpoint import prune_transient_checkpoints, save_checkpoint
from .grpo import (
    snapshot_old_logps,
    two_layer_grpo_segment_loss_sums,
)
from .resume import reconcile_resume_artifacts


def rank_batch_positions(*, batch_size: int, world_size: int, rank: int) -> list[int]:
    if batch_size % world_size:
        raise ValueError("prompt batch must be divisible by world size")
    return list(range(rank, batch_size, world_size))


def _writer_segment(result: TrajectoryResult):
    matches = [segment for segment in result.segments if segment.stage == "writer"]
    if not matches:
        raise RuntimeError(
            f"rollout {result.rollout_index} has no writer policy segment"
        )
    try:
        selected = result.segments[result.writer_policy_segment_index]
    except IndexError as exc:
        raise RuntimeError("invalid original writer segment index") from exc
    if selected.stage != "writer" or selected is not matches[0]:
        raise RuntimeError(
            "Writer policy credit must use the original writer completion"
        )
    if selected.response_text != result.policy_writer_text:
        raise RuntimeError("policy text does not match the selected original completion")
    return selected


def _mean_across_ranks(value_sum: float, count: float, device: torch.device) -> float:
    values = torch.tensor([value_sum, float(count)], dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return float((values[0] / values[1]).item()) if values[1].item() else 0.0


def _global_moments(
    values: torch.Tensor, mask: torch.Tensor, device: torch.device
) -> tuple[float, float, int]:
    selected = values[mask].to(dtype=torch.float64)
    stats = torch.tensor([
        float(selected.sum().item()),
        float((selected * selected).sum().item()),
        float(selected.numel()),
    ], dtype=torch.float64, device=device)
    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    count = int(stats[2].item())
    if not count:
        return 0.0, 0.0, 0
    mean = float((stats[0] / stats[2]).item())
    variance = max(0.0, float((stats[1] / stats[2]).item()) - mean * mean)
    return mean, variance, count


def _global_ratio(
    numerator: float, denominator: float, device: torch.device
) -> float:
    values = torch.tensor(
        [float(numerator), float(denominator)], dtype=torch.float64, device=device
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return float((values[0] / values[1]).item()) if values[1].item() else 0.0


def _direct_write_counts(result: TrajectoryResult) -> dict[str, int]:
    outcome = result.writer_outcome or {}
    return {
        "raw": int(outcome.get("raw_write_count") or 0),
        "validated": int(outcome.get("validated_write_count") or 0),
        "rejected": int(outcome.get("rejected_write_count") or 0),
        "executed": int(outcome.get("executed_write_count") or 0),
    }


def _reward_components(result: TrajectoryResult) -> dict[str, Any]:
    scores = result.scores.as_dict()
    return required_update_primary_components(
        {category: scores[category] for category in JUDGED_CATEGORIES},
        result.active_category_mask,
        {
            category: scores[f"reward_mask_{category}"]
            for category in JUDGED_CATEGORIES
        },
    )


def _audit(
    path: Path, result: TrajectoryResult, *, step: int, rank: int,
    dynamic_sampling: dict[str, Any] | None = None,
) -> None:
    components = _reward_components(result)
    _write_jsonl(path, {
        "rollout_step": step, "rank": rank, "rollout": result.rollout_index,
        "sample_id": result.sample_id, "scores": result.scores.as_dict(),
        "sample_kind": result.sample_kind,
        "active_category_mask": result.active_category_mask,
        "teacher_update_mask": result.active_category_mask,
        "slot_supervision_mask": result.slot_supervision_mask,
        "required_update_primary_score": components["required_update_score"],
        "preservation_score": components["preservation_score"],
        "required_update_complete": components["required_update_complete"],
        "dynamic_sampling": dynamic_sampling or {},
        "category_objective_masses": category_objective_masses(
            result.active_category_mask, result.slot_supervision_mask
        ),
        "slot_decisions": result.slot_decisions,
        "fixed_slot_contract_valid": result.fixed_slot_contract_valid,
        "policy_fixed_slot_contract_valid": (
            result.policy_fixed_slot_contract_valid
        ),
        "token_credit_error": result.token_credit_error,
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
        "constraints": result.constraints.as_dict(),
        "shared_no_action": result.shared_no_action,
        "downstream_source_rollout": result.downstream_source_rollout,
        "policy_invalid_reason": result.policy_invalid_reason,
        "infrastructure_error": result.infrastructure_error,
        "writer_text": result.writer_text,
        "policy_writer_text": result.policy_writer_text,
        "writer_outcome": result.writer_outcome,
        "executed_actions": result.executed_actions,
        "final_plan": result.final_plan,
        "applied_plan": result.applied_plan,
        "selected_references": result.selected_references,
        "judge": result.judge,
        "segments": [{
            "stage": segment.stage,
            "response_tokens": len(segment.response_ids),
            "response_preview": segment.response_text[:4000],
        } for segment in result.segments],
    })


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--teacher-jsonl", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=ROLLOUT_STEPS)
    parser.add_argument(
        "--stop-after-step", type=int,
        help=(
            "Stop this invocation after the requested rollout step while keeping "
            "the full --max-steps schedule. Choose step 1 for a smoke test "
            "or a five-step milestone for evaluation."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=PROMPT_BATCH_SIZE)
    parser.add_argument("--rollout-n", type=int, default=ROLLOUT_N)
    parser.add_argument("--policy-update-epochs", type=int, default=POLICY_UPDATE_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--kl-coefficient", type=float, default=KL_COEFFICIENT)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--writer-max-tokens", type=int, default=1536)
    parser.add_argument("--max-actions-per-shot", type=int, default=8)
    parser.add_argument("--max-memory-entries", type=int, default=24)
    parser.add_argument("--max-description-tokens", type=int, default=256)
    parser.add_argument("--judge-concurrency-per-rank", type=int, default=4)
    parser.add_argument(
        "--dynamic-candidate-groups-per-rank", type=int,
        default=DYNAMIC_CANDIDATE_GROUPS_PER_RANK,
    )
    parser.add_argument("--save-frequency", type=int, default=SAVE_FREQUENCY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distributed-timeout-hours", type=float, default=36.0)
    parser.add_argument("--resume-checkpoint", type=Path)
    return parser.parse_args()


def _validate_contract(args: argparse.Namespace) -> None:
    actual = (args.batch_size, args.rollout_n, args.save_frequency)
    expected = (PROMPT_BATCH_SIZE, ROLLOUT_N, SAVE_FREQUENCY)
    if actual != expected or args.max_steps != ROLLOUT_STEPS:
        raise ValueError(
            "writer training contract is fixed to B16/N8/save1 and "
            f"{ROLLOUT_STEPS} rollout steps; "
            f"got steps={args.max_steps}, B/N/save={actual}"
        )
    stop_after_step = args.max_steps if args.stop_after_step is None else args.stop_after_step
    if not 0 < stop_after_step <= args.max_steps:
        raise ValueError(
            "stop-after-step must be positive and no greater than max-steps: "
            f"stop={stop_after_step}, max={args.max_steps}"
        )
    milestone_interval = 5
    if stop_after_step != 1 and stop_after_step % milestone_interval:
        raise ValueError(
            f"stop-after-step must be 1 or a multiple of {milestone_interval}"
        )
    if args.policy_update_epochs != POLICY_UPDATE_EPOCHS:
        raise ValueError(
            "policy update epochs are fixed for the writer: "
            f"expected {POLICY_UPDATE_EPOCHS}, got {args.policy_update_epochs}"
        )
    if args.temperature != 1.0 or args.top_p != 0.95:
        raise ValueError("sampling is fixed to temperature=1.0 and top_p=0.95")
    if args.learning_rate not in ALLOWED_LEARNING_RATES:
        raise ValueError(
            f"learning rate must be one of {ALLOWED_LEARNING_RATES}, "
            f"got {args.learning_rate}"
        )
    if args.kl_coefficient != KL_COEFFICIENT:
        raise ValueError(
            f"writer KL coefficient is fixed to {KL_COEFFICIENT}, "
            f"got {args.kl_coefficient}"
        )
    if args.dynamic_candidate_groups_per_rank not in {
        DYNAMIC_CANDIDATE_GROUPS_PER_RANK,
        DYNAMIC_CANDIDATE_GROUPS_PER_RANK * 2,
    }:
        raise ValueError(
            "writer dynamic candidate cap must be 16 (8 GPUs) or 32 (4 GPUs)"
        )
    assert_frozen_prompt()


def main() -> None:
    args = _parse_args()
    _validate_contract(args)
    stop_after_step = args.max_steps if args.stop_after_step is None else args.stop_after_step
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl", timeout=timedelta(hours=args.distributed_timeout_hours)
    )
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if world_size not in ALLOWED_WORLD_SIZES:
        raise ValueError(
            f"formal B16/N8 training requires 4 or 8 GPUs, got {world_size}"
        )
    if args.dynamic_candidate_groups_per_rank * world_size != DYNAMIC_CANDIDATE_GROUPS_TOTAL:
        raise ValueError(
            "dynamic candidate capacity must remain 128 globally: "
            f"per_rank={args.dynamic_candidate_groups_per_rank}, world={world_size}"
        )
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(str(args.base_model_path))
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.base_model_path), torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to(device)
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    if args.resume_checkpoint:
        model = PeftModel.from_pretrained(base, str(args.resume_checkpoint), is_trainable=True)
        initialization_audit: dict[str, Any] = {
            "resume_checkpoint": str(args.resume_checkpoint.resolve())
        }
        _, reference_fingerprint = _adapter_audit_logits(model, processor, device)
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0,
            bias="none", task_type="CAUSAL_LM", target_modules="all-linear",
            exclude_modules=r".*visual.*",
        ))
        initialization_audit, reference_fingerprint = _verify_new_adapter(
            model, processor, device
        )
    model.train()
    ddp = DistributedDataParallel(
        model, device_ids=[local_rank], output_device=local_rank,
        broadcast_buffers=False, find_unused_parameters=True,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in ddp.parameters() if parameter.requires_grad],
        lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.0,
    )

    rows = [sanitize_row(row) for row in load_jsonl(args.train_jsonl)]
    if len(rows) != TRAIN_ROWS:
        raise ValueError(f"formal contract expects {TRAIN_ROWS} train rows, got {len(rows)}")
    teacher_reference_map = load_teacher_reference_map(
        args.teacher_jsonl, policy_rows=rows
    )
    candidate_groups_per_step = args.dynamic_candidate_groups_per_rank * world_size
    schedule = build_rollout_schedule(
        dataset_size=len(rows), batch_size=candidate_groups_per_step,
        steps=args.max_steps, seed=args.seed,
    )
    schedule_payload = [list(batch.indices) for batch in schedule]
    schedule_sha = hashlib.sha256(
        json.dumps(schedule_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    resume_step = 0
    optimizer_step = 0
    if args.resume_checkpoint:
        state = json.loads(
            (args.resume_checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
        paper_schedule = role_fields(state).get("training_contract_version") == PAPER_WRITER_CONTRACT
        state = training_fields(state)
        resume_step = int(state["rollout_step"])
        if resume_step <= 0 or resume_step >= args.max_steps:
            raise ValueError(
                f"resume step {resume_step} must be positive and less than "
                f"target max steps {args.max_steps}"
            )
        if resume_step >= stop_after_step:
            raise ValueError(
                f"resume step {resume_step} must be less than stop-after-step "
                f"{stop_after_step}"
            )
        schedule_prefix_sha = hashlib.sha256(
            json.dumps(
                schedule_payload[:resume_step], separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        required = {
            "training_contract_version": TRAINING_CONTRACT_VERSION,
            "reward_version": REWARD_VERSION,
            "world_size": world_size,
        }
        for key, value in required.items():
            if state.get(key) != value:
                raise ValueError(f"resume checkpoint {key} mismatch")
        checkpoint_schedule_sha = state.get("schedule_sha256")
        allowed_schedules = {schedule_sha, schedule_prefix_sha}
        if paper_schedule and resume_step <= 40:
            allowed_schedules.add(hashlib.sha256(json.dumps(
                schedule_payload[:40], separators=(",", ":")
            ).encode()).hexdigest())
        if checkpoint_schedule_sha not in allowed_schedules:
            raise ValueError(
                "resume checkpoint schedule_sha256 mismatch: expected a validated "
                "schedule for this checkpoint"
            )
        optimizer_step = int(state["optimizer_step"])
        optimizer.load_state_dict(torch.load(
            args.resume_checkpoint / "optimizer.pt", map_location=device
        ))
        rng = torch.load(
            args.resume_checkpoint / f"rng_state_rank{rank}.pt",
            map_location="cpu", weights_only=False,
        )
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch_cpu"])
        torch.cuda.set_rng_state(rng["torch_cuda"], device=device)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        reconcile_resume_artifacts(args.run_dir, resume_step=resume_step)
    dist.barrier()
    limits = PolicyLimits(
        max_actions_per_shot=args.max_actions_per_shot,
        max_memory_entries=args.max_memory_entries,
        max_description_tokens=args.max_description_tokens,
    )
    api_key = os.getenv("DASHSCOPE_API_KEY", "")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY is required for the semantic judge")
    client = QwenClient(
        api_key=api_key,
        endpoint=os.getenv("QWEN_JUDGE_ENDPOINT", ENDPOINT),
        model=os.getenv("QWEN_JUDGE_MODEL", MODEL),
        ledger_path=args.run_dir / f"logs/judge_usage_rank{rank}.jsonl",
        cache_dir=Path(os.getenv("QWEN_JUDGE_CACHE_DIR", str(args.run_dir / "judge_cache"))),
        timeout_seconds=float(os.getenv("QWEN_JUDGE_TIMEOUT_SECONDS", "600")),
        max_attempts=int(os.getenv("QWEN_JUDGE_NETWORK_ATTEMPTS", "3")),
    )
    evaluator = TeacherReferenceEvaluator(
        client, max_concurrency=args.judge_concurrency_per_rank
    )
    if rank == 0:
        config = {
            **{key: str(value) if isinstance(value, Path) else value
               for key, value in vars(args).items()},
            "world_size": world_size,
            "training_contract_version": TRAINING_CONTRACT_VERSION,
            "parent_training_contract_version": (
                state.get("training_contract_version") if args.resume_checkpoint else None
            ),
            "reward_version": REWARD_VERSION,
            "judge": {
                "protocol_version": PROTOCOL_VERSION,
                "system_prompt_sha256": EXPECTED_SYSTEM_PROMPT_SHA256,
                "input_fields_per_call": [
                    "CATEGORY", "GEMINI_TEACHER_REFERENCES", "CANDIDATE_REFERENCES"
                ],
                "category_reward": "semantic entity set and explicit text match YES/NO",
                "judge_execution": (
                    "lazy positive-payload-only category evaluation after all "
                    "deterministic payload gates"
                ),
                "update_category_reward": (
                    "executed mutation + no normalized-exact duplicate "
                    "+ exact created-state retriever link + judge YES=+1; "
                    "every other available policy outcome=-1"
                ),
                "preservation_category_reward": "no executed mutation=+1; unnecessary executed mutation=-1",
                "scalar_aggregation": {
                    "method": "required_update_primary_diagnostic_only",
                    "required_incomplete": "weighted required-category success fraction only",
                    "required_complete": "1 + 0.1 * weighted preservation success fraction",
                    "preservation_control": "weighted preservation success fraction",
                    "mutation_category_weights": MUTATION_CATEGORY_WEIGHTS,
                    "preservation_category_weights": PRESERVATION_CATEGORY_WEIGHTS,
                },
                "optimization": (
                    "vector DAPO over six prompt/category/layer units; independent "
                    "N=8 mixed-only gate/payload advantages; span-balanced "
                    "semantic value loss on the original completion"
                ),
                "dynamic_sampling": {
                    "effective_prompt_groups": args.batch_size,
                    "candidate_groups_per_rank_cap": args.dynamic_candidate_groups_per_rank,
                    "mixed_unit": "normalize",
                    "all_success_unit": "skip",
                    "all_failure_unit": "skip_and_resample_prompt",
                },
                "group_difficulty_normalization": "disabled",
                "policy_credit": (
                    "only original-completion decision values receive gate credit; "
                    "only original-completion scalar leaves under writes receive "
                    "payload credit; writer generates exactly once"
                ),
                "canonicalization": (
                    "deterministic ADD/UPDATE/DELETE decision aliases with non-empty "
                    "writes become WRITE; no model-generated writer retry"
                ),
                "kl": "raw-base KL once over every original writer completion token",
                "diagnostic_full_reward": "character AND environment AND noteworthy",
            },
            "pipeline": "trainable_slim_direct_fixed_slots writer -> deterministic controller/text apply -> frozen direct retriever -> semantic teacher-reference judge",
            "memory_update_pipeline": "trainable_slim_direct_fixed_slots",
            "verifier": "absent",
            "teacher_dependency": {
                "gold_pre_shot_bank": True,
                "teacher_reference_feature_set_for_judge": True,
                "teacher_first_frame_desc_for_judge": False,
                "teacher_actions_or_retriever_plan_for_generation": False,
                "offline_teacher_lineage_for_category_update_mask": True,
                "teacher_first_frame_desc_for_generation": False,
            },
            "schedule_sha256": schedule_sha,
            "resume_schedule_prefix_sha256": (
                schedule_prefix_sha if args.resume_checkpoint else None
            ),
            "resume_step": resume_step,
            "effective_prompt_visits": args.max_steps * args.batch_size,
            "candidate_prompt_capacity": args.max_steps * candidate_groups_per_step,
            "continuation_prompt_visits": (
                args.max_steps - resume_step
            ) * args.batch_size,
            "effective_epochs": args.max_steps * args.batch_size / len(rows),
            "initialization_audit": initialization_audit,
        }
        (args.run_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (args.run_dir / "rollout_schedule.json").write_text(
            json.dumps({
                "seed": args.seed, "sha256": schedule_sha,
                "steps": [{
                    "step": item.step,
                    "sample_ids": [rows[index]["sample_id"] for index in item.indices],
                    "epoch_positions": list(item.epoch_positions),
                } for item in schedule],
            }, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    dist.barrier()

    reference_checked = bool(args.resume_checkpoint)
    metrics_path = args.run_dir / "logs/metrics.jsonl"
    completed_step = resume_step
    for rollout_step in range(resume_step + 1, stop_after_step + 1):
        started = time.time()
        scheduled = schedule[rollout_step - 1]
        candidate_batch = [rows[index] for index in scheduled.indices]
        local_candidate_positions = rank_batch_positions(
            batch_size=candidate_groups_per_step,
            world_size=world_size,
            rank=rank,
        )
        result_groups: list[list[TrajectoryResult]] = []
        accepted_metadata: list[dict[str, Any]] = []
        local_dynamic_status_counts: Counter[str] = Counter()
        local_candidate_group_count = 0
        local_candidate_reward_sum = 0.0
        local_candidate_trajectory_count = 0
        audit_path = (
            args.run_dir / f"logs/trajectories/step_{rollout_step:04d}_rank_{rank}.jsonl"
        )
        filtered_audit_path = (
            args.run_dir
            / f"logs/filtered_trajectories/step_{rollout_step:04d}_rank_{rank}.jsonl"
        )
        dynamic_path = (
            args.run_dir
            / f"logs/dynamic_sampling/step_{rollout_step:04d}_rank_{rank}.jsonl"
        )
        for path in (audit_path, filtered_audit_path, dynamic_path):
            path.unlink(missing_ok=True)

        global_accepted_so_far = 0
        for candidate_ordinal, batch_position in enumerate(local_candidate_positions):
            row = candidate_batch[batch_position]
            generation_lock = asyncio.Lock()
            actors = []
            for _ in range(args.rollout_n):
                actor = TransformersSegmentActor(
                    model=ddp, processor=processor, device=device,
                    do_sample=True, temperature=args.temperature, top_p=args.top_p,
                )
                actor._lock = generation_lock
                actors.append(actor)
            workspace = (
                args.run_dir / f"candidate_workspaces/step{rollout_step}/rank{rank}"
                / f"candidate_{candidate_ordinal:02d}_position_{batch_position:03d}"
            )
            group = asyncio.run(execute_group(
                row, actors, evaluator=evaluator,
                teacher_feature_set=teacher_reference_map[str(row["sample_id"])],
                limits=limits,
                workspace_root=workspace,
                context={
                    "phase": "train", "rollout_step": rollout_step,
                    "rank": rank, "batch_position": batch_position,
                    "candidate_ordinal": candidate_ordinal,
                },
                writer_max_tokens=args.writer_max_tokens,
            ))
            local_candidate_group_count += 1
            teacher_masks = [result.active_category_mask for result in group]
            if not teacher_masks or any(mask != teacher_masks[0] for mask in teacher_masks):
                raise RuntimeError("one N=8 prompt group must share one teacher update mask")
            vector = two_layer_group_advantages(
                [result.layer_rewards for result in group],
                [result.layer_valid_masks for result in group],
            )
            dynamic = {
                "accepted": bool(vector["accepted"]),
                "status": str(vector["status"]),
                "unit_status": vector["unit_status"],
                "diagnostic_scalar_rewards": [
                    float(result.scores.reward) for result in group
                ],
            }
            local_candidate_reward_sum += sum(
                float(result.scores.reward) for result in group
            )
            local_candidate_trajectory_count += len(group)
            signal_eligible = bool(dynamic["accepted"])
            status = str(dynamic["status"])
            local_dynamic_status_counts[status] += 1
            local_eligible = torch.tensor(
                int(signal_eligible), dtype=torch.int64, device=device
            )
            round_eligibility = [torch.empty_like(local_eligible) for _ in range(world_size)]
            dist.all_gather(round_eligibility, local_eligible)
            eligible_ranks = [
                source_rank
                for source_rank, value in enumerate(round_eligibility)
                if int(value.item()) == 1
            ]
            remaining = args.batch_size - global_accepted_so_far
            selected_ranks = set(eligible_ranks[:remaining])
            accepted = signal_eligible and rank in selected_ranks
            accepted_this_round = min(remaining, len(eligible_ranks))
            global_accepted_so_far += accepted_this_round
            if signal_eligible and not accepted:
                local_dynamic_status_counts["surplus_signal"] += 1
            metadata = {
                **dynamic,
                "signal_eligible": signal_eligible,
                "accepted": accepted,
                "filter_reason": (
                    None if accepted
                    else "surplus_signal" if signal_eligible
                    else status
                ),
                "candidate_ordinal": candidate_ordinal,
                "origin_rank": rank,
                "batch_position": batch_position,
                "epoch_position": scheduled.epoch_positions[batch_position],
                "sample_id": str(row["sample_id"]),
                "accepted_index": len(result_groups) if accepted else None,
            }
            _write_jsonl(dynamic_path, metadata)
            if accepted:
                result_groups.append(group)
                accepted_metadata.append(metadata)
                for result in group:
                    _audit(
                        audit_path, result, step=rollout_step, rank=rank,
                        dynamic_sampling=metadata,
                    )
            else:
                for result in group:
                    _audit(
                        filtered_audit_path, result, step=rollout_step, rank=rank,
                        dynamic_sampling=metadata,
                    )

            if global_accepted_so_far >= args.batch_size:
                break

        local_accepted = torch.tensor(
            len(result_groups), dtype=torch.int64, device=device
        )
        accepted_total = local_accepted.clone()
        dist.all_reduce(accepted_total, op=dist.ReduceOp.SUM)
        if int(accepted_total.item()) != args.batch_size:
            raise RuntimeError(
                "DAPO dynamic sampling exhausted its candidate cap before "
                f"filling B={args.batch_size}: local={len(result_groups)}, "
                f"global={int(accepted_total.item())}, "
                f"cap_per_rank={args.dynamic_candidate_groups_per_rank}"
            )
        # Dynamic sampling can accept an uneven number of groups on each
        # generation rank. Redistribute the small, text-only TrajectoryResult
        # objects so every DDP rank performs the same number of forwards and
        # backward accumulations. This mirrors a centralized rollout buffer and
        # avoids relying on uneven-rank DDP behavior.
        local_accepted_payload = [
            (metadata, group)
            for metadata, group in zip(
                accepted_metadata, result_groups, strict=True
            )
        ]
        gathered_payloads: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_payloads, local_accepted_payload)
        global_accepted_payload = sorted(
            [item for payload in gathered_payloads for item in payload],
            key=lambda item: (
                int(item[0]["candidate_ordinal"]),
                int(item[0]["origin_rank"]),
            ),
        )
        if len(global_accepted_payload) != args.batch_size:
            raise RuntimeError("redistributed DAPO buffer does not contain B=16 groups")
        groups_per_rank = args.batch_size // world_size
        assigned = global_accepted_payload[
            rank * groups_per_rank:(rank + 1) * groups_per_rank
        ]
        if len(assigned) != groups_per_rank:
            raise RuntimeError("DAPO buffer redistribution produced an uneven DDP batch")
        result_groups = [item[1] for item in assigned]
        global_accepted_positions = [
            int(item[0]["batch_position"]) for item in global_accepted_payload
        ]
        dynamic_status_names = (
            "vector_signal",
            "no_vector_signal",
            "surplus_signal",
        )
        dynamic_status_counts = torch.tensor(
            [local_dynamic_status_counts[name] for name in dynamic_status_names],
            dtype=torch.int64,
            device=device,
        )
        candidate_group_count = torch.tensor(
            local_candidate_group_count, dtype=torch.int64, device=device
        )
        dist.all_reduce(dynamic_status_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(candidate_group_count, op=dist.ReduceOp.SUM)
        candidate_reward_mean = _mean_across_ranks(
            local_candidate_reward_sum,
            local_candidate_trajectory_count,
            device,
        )

        results = [result for group in result_groups for result in group]

        full_rewards = torch.tensor(
            [result.scores.full_reward for result in results],
            dtype=torch.float32,
            device=device,
        )
        rewards = torch.tensor(
            [result.scores.reward for result in results],
            dtype=torch.float32, device=device,
        )
        outcome_mask = torch.tensor(
            [bool(result.scores.outcome_mask) for result in results],
            dtype=torch.bool, device=device,
        )
        material_mask = torch.tensor(
            [result.sample_kind == "material_transition" for result in results],
            dtype=torch.bool, device=device,
        )
        preservation_mask = torch.tensor(
            [result.sample_kind == "preservation_control" for result in results],
            dtype=torch.bool, device=device,
        )
        category_values = {
            category: torch.tensor(
                [float(getattr(result.scores, category)) for result in results],
                dtype=torch.float32, device=device,
            )
            for category in JUDGED_CATEGORIES
        }
        category_valid_masks = {
            category: torch.tensor(
                [
                    bool(getattr(result.scores, f"reward_mask_{category}"))
                    for result in results
                ],
                dtype=torch.bool, device=device,
            )
            for category in JUDGED_CATEGORIES
        }
        teacher_update_masks = {
            category: torch.tensor(
                [bool(result.active_category_mask[category]) for result in results],
                dtype=torch.bool, device=device,
            )
            for category in JUDGED_CATEGORIES
        }
        raw_write_mutation_masks = {
            category: torch.tensor(
                [bool(result.raw_write_mutation_mask[category]) for result in results],
                dtype=torch.bool, device=device,
            )
            for category in JUDGED_CATEGORIES
        }
        executed_mutation_masks = {
            category: torch.tensor(
                [bool(result.executed_mutation_mask[category]) for result in results],
                dtype=torch.bool, device=device,
            )
            for category in JUDGED_CATEGORIES
        }
        duplicate_state_description_masks = {
            category: torch.tensor(
                [
                    bool(result.duplicate_state_description_mask[category])
                    for result in results
                ],
                dtype=torch.bool,
                device=device,
            )
            for category in JUDGED_CATEGORIES
        }
        action_linked_reference_masks = {
            category: torch.tensor(
                [bool(result.action_linked_reference_mask[category]) for result in results],
                dtype=torch.bool, device=device,
            )
            for category in JUDGED_CATEGORIES
        }

        scalar_valid_mask = torch.ones(len(results), dtype=torch.bool, device=device)
        for category in JUDGED_CATEGORIES:
            scalar_valid_mask &= category_valid_masks[category]

        vector_groups: list[dict[str, Any]] = []
        group_offsets: list[int] = []
        unit_status_names = (
            "signal", "all_success", "all_failure_skip", "insufficient",
            "zero_variance",
        )
        local_unit_status_counts: Counter[str] = Counter()
        local_signal_prompt_groups = 0
        cursor = 0
        for group in result_groups:
            group_offsets.append(cursor)
            vector = two_layer_group_advantages(
                [result.layer_rewards for result in group],
                [result.layer_valid_masks for result in group],
            )
            if not vector["accepted"]:
                raise RuntimeError("redistributed DAPO group lost its vector signal")
            vector_groups.append(vector)
            local_signal_prompt_groups += 1
            for category in JUDGED_CATEGORIES:
                for layer in LAYERS:
                    local_unit_status_counts[
                        vector["unit_status"][category][layer]
                    ] += 1
            cursor += len(group)

        segments = [_writer_segment(result) for result in results]
        old_logps = snapshot_old_logps(ddp, processor, device, segments)
        selected = list(range(len(results)))
        trajectory_trainable = torch.zeros(
            len(results), dtype=torch.bool, device=device
        )
        signal_prompt_groups = torch.tensor(
            local_signal_prompt_groups, dtype=torch.int64, device=device,
        )
        unit_status_counts = torch.tensor(
            [local_unit_status_counts[status] for status in unit_status_names],
            dtype=torch.int64, device=device,
        )
        global_selected = torch.tensor(len(selected), dtype=torch.int64, device=device)
        for value in (signal_prompt_groups, unit_status_counts, global_selected):
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        if int(signal_prompt_groups.item()) != args.batch_size:
            raise RuntimeError(
                "DAPO accepted groups must all have vector advantage: "
                f"expected {args.batch_size}, got {int(signal_prompt_groups.item())}"
            )
        if int(global_selected.item()) != args.batch_size * args.rollout_n:
            raise RuntimeError(
                "DAPO KL batch must contain every accepted rollout: "
                f"expected {args.batch_size * args.rollout_n}, "
                f"got {int(global_selected.item())}"
            )

        # Build disjoint policy terms. Category masses are fixed per prompt;
        # WRITE splits one category equally across gate and payload. KEEP gives
        # its full category mass to the gate. There is no batch/group-difficulty
        # reweighting after filtering.
        terms_by_result: list[list[dict[str, Any]]] = [
            [] for _ in results
        ]
        flattened_advantage_values: list[float] = []
        for group_index, group in enumerate(result_groups):
            offset = group_offsets[group_index]
            teacher_mask = group[0].active_category_mask
            supervision_masks = [result.slot_supervision_mask for result in group]
            if any(mask != supervision_masks[0] for mask in supervision_masks):
                raise RuntimeError("one N=8 group must share slot supervision mask")
            masses = category_objective_masses(
                teacher_mask, supervision_masks[0]
            )
            vector = vector_groups[group_index]
            for local_index in range(len(group)):
                result_index = offset + local_index
                result = results[result_index]
                if result.token_credit is None:
                    continue
                for category in JUDGED_CATEGORIES:
                    write = result.slot_decisions[category] == "WRITE"
                    for layer in LAYERS:
                        unit_trainable = vector["trainable"][category][layer]
                        if not bool(unit_trainable[local_index]):
                            continue
                        fraction = 0.5 if write else (1.0 if layer == "gate" else 0.0)
                        objective_mass = masses[category] * fraction
                        if objective_mass <= 0.0:
                            continue
                        advantage = float(
                            vector["advantages"][category][layer][local_index].item()
                        )
                        terms_by_result[result_index].append({
                            "category": category,
                            "layer": layer,
                            "advantage": advantage,
                            "objective_mass": objective_mass,
                            "token_mask": result.token_credit.mask(category, layer),
                        })
                        flattened_advantage_values.append(advantage)
                        trajectory_trainable[result_index] = True

        completion_token_count = torch.tensor(
            sum(len(segment.response_ids) for segment in segments),
            dtype=torch.float64, device=device,
        )
        dist.all_reduce(completion_token_count, op=dist.ReduceOp.SUM)
        global_completion_token_count = float(completion_token_count.item())
        if global_completion_token_count <= 0.0:
            raise RuntimeError("global completion-token denominator must be positive")

        update_metrics: list[dict[str, Any]] = []
        for policy_epoch in range(args.policy_update_epochs):
            optimizer.zero_grad(set_to_none=True)
            details_list: list[dict[str, float]] = []
            for position, index in enumerate(selected):
                sync = contextlib.nullcontext() if position == len(selected) - 1 else ddp.no_sync()
                with sync:
                    policy_sum, kl_sum, details = two_layer_grpo_segment_loss_sums(
                        ddp, processor, device, segments[index],
                        old_logp=old_logps[index],
                        policy_terms=terms_by_result[index],
                        clip_epsilon=args.clip_epsilon,
                        kl_coefficient=args.kl_coefficient,
                    )
                    loss = world_size * (
                        policy_sum / float(args.batch_size * args.rollout_n)
                        + kl_sum / global_completion_token_count
                    )
                    loss.backward()
                details_list.append({
                    **details,
                    "metric_weight": details["token_count"],
                })
            grad_norm = 0.0
            grad_norm = float(torch.nn.utils.clip_grad_norm_([
                parameter for parameter in ddp.parameters() if parameter.requires_grad
            ], 1.0).item())
            optimizer.step()
            optimizer_step += 1
            dist.barrier()
            completion_weighted_metrics = {key: _mean_across_ranks(
                sum(item[key] * item["token_count"] for item in details_list),
                sum(item["token_count"] for item in details_list),
                device,
            ) for key in (
                "ratio_mean", "kl_mean", "kl_penalty_mean",
                "ratio_outside_fraction", "sampled_entropy",
                "actor_logp_mean", "old_logp_mean", "reference_logp_mean",
            )}
            policy_weighted_metrics = {key: _mean_across_ranks(
                sum(
                    item[key] * item["policy_token_count"]
                    for item in details_list
                ),
                sum(item["policy_token_count"] for item in details_list),
                device,
            ) for key in (
                "policy_ratio_mean", "clip_fraction",
                "policy_ratio_outside_fraction",
            )}
            policy_loss_mean = _mean_across_ranks(
                sum(item["policy_loss"] for item in details_list),
                len(details_list),
                device,
            )
            update_metrics.append({
                "policy_epoch": float(policy_epoch),
                "signal_group_count": float(signal_prompt_groups.item()),
                "kl_trajectory_count": float(global_selected.item()),
                "global_completion_token_count": global_completion_token_count,
                "grad_norm": _mean_across_ranks(grad_norm, 1, device),
                "loss": policy_loss_mean + completion_weighted_metrics["kl_penalty_mean"],
                "policy_loss": policy_loss_mean,
                **completion_weighted_metrics,
                **policy_weighted_metrics,
                "policy_token_fraction": _mean_across_ranks(
                    sum(item["policy_token_count"] for item in details_list),
                    sum(item["token_count"] for item in details_list),
                    device,
                ),
                "policy_unit_count": int(_mean_across_ranks(
                    sum(item["policy_unit_count"] for item in details_list),
                    1,
                    device,
                )),
            })

        reference_max_diff = 0.0
        actor_reference_diff = 0.0
        if not reference_checked and optimizer_step > 0:
            actor_logits, current_reference = _adapter_audit_logits(ddp.module, processor, device)
            reference_max_diff = float((current_reference - reference_fingerprint).abs().max().item())
            actor_reference_diff = float((actor_logits - current_reference).abs().max().item())
            if reference_max_diff > 1e-5:
                raise RuntimeError(f"frozen raw-base reference changed: {reference_max_diff}")
            reference_checked = True

        reward_mean, reward_variance, unmasked_count = _global_moments(
            rewards, scalar_valid_mask, device
        )
        full_reward_mean, full_reward_variance, _ = _global_moments(
            full_rewards, scalar_valid_mask, device
        )
        material_reward_mean, _, material_count = _global_moments(
            rewards, scalar_valid_mask & material_mask, device
        )
        preservation_reward_mean, _, preservation_count = _global_moments(
            rewards, scalar_valid_mask & preservation_mask, device
        )
        category_metrics = {}
        for category in JUDGED_CATEGORIES:
            mean, _, count = _global_moments(
                category_values[category],
                category_valid_masks[category],
                device,
            )
            update_mean, _, update_count = _global_moments(
                category_values[category],
                category_valid_masks[category] & teacher_update_masks[category],
                device,
            )
            preserve_mean, _, preserve_count = _global_moments(
                category_values[category],
                category_valid_masks[category] & ~teacher_update_masks[category],
                device,
            )
            category_metrics[f"train/{category}_reward_valid"] = mean
            category_metrics[f"train/{category}_trajectory_count"] = count
            category_metrics[f"train/{category}_update_reward_valid"] = update_mean
            category_metrics[f"train/{category}_update_trajectory_count"] = update_count
            category_metrics[f"train/{category}_preservation_reward_valid"] = preserve_mean
            category_metrics[f"train/{category}_preservation_trajectory_count"] = preserve_count
            category_metrics[f"train/{category}_raw_write_mutation_rate"] = (
                _mean_across_ranks(
                    float(raw_write_mutation_masks[category].sum()), len(results), device
                )
            )
            category_metrics[f"train/{category}_executed_mutation_rate"] = (
                _mean_across_ranks(
                    float(executed_mutation_masks[category].sum()), len(results), device
                )
            )
            category_metrics[
                f"train/{category}_duplicate_state_description_rate"
            ] = _mean_across_ranks(
                float(duplicate_state_description_masks[category].sum()),
                len(results),
                device,
            )
            category_metrics[
                f"train/{category}_duplicate_among_executed_rate"
            ] = _global_ratio(
                float(duplicate_state_description_masks[category].sum()),
                float(executed_mutation_masks[category].sum()),
                device,
            )
            category_metrics[f"train/{category}_action_linked_reference_rate"] = (
                _mean_across_ranks(
                    float(action_linked_reference_masks[category].sum()),
                    len(results), device,
                )
            )
            category_metrics[
                f"train/{category}_executed_but_unlinked_reference_rate"
            ] = _mean_across_ranks(
                float((
                    executed_mutation_masks[category]
                    & ~action_linked_reference_masks[category]
                ).sum()),
                len(results), device,
            )
            required_count = float(teacher_update_masks[category].sum())
            category_metrics[
                f"train/{category}_required_update_action_link_rate"
            ] = _global_ratio(
                float((
                    teacher_update_masks[category]
                    & action_linked_reference_masks[category]
                ).sum()),
                required_count,
                device,
            )
            category_metrics[
                f"train/{category}_required_update_executed_but_unlinked_rate"
            ] = _global_ratio(
                float((
                    teacher_update_masks[category]
                    & executed_mutation_masks[category]
                    & ~action_linked_reference_masks[category]
                ).sum()),
                required_count,
                device,
            )
            for layer in LAYERS:
                layer_values = torch.tensor(
                    [result.layer_rewards[category][layer] for result in results],
                    dtype=torch.float32,
                    device=device,
                )
                layer_mask = torch.tensor(
                    [bool(result.layer_valid_masks[category][layer]) for result in results],
                    dtype=torch.bool,
                    device=device,
                )
                layer_mean, layer_variance, layer_count = _global_moments(
                    layer_values, layer_mask, device
                )
                category_metrics[f"train/{category}_{layer}_reward"] = layer_mean
                category_metrics[f"train/{category}_{layer}_reward_variance"] = (
                    layer_variance
                )
                category_metrics[f"train/{category}_{layer}_trajectory_count"] = (
                    layer_count
                )
            category_metrics[f"train/{category}_write_decision_rate"] = (
                _mean_across_ranks(
                    sum(result.slot_decisions[category] == "WRITE" for result in results),
                    len(results),
                    device,
                )
            )
            category_metrics[f"train/{category}_fully_action_linked_rate"] = (
                _mean_across_ranks(
                    sum(
                        int(
                            (result.action_linked_provenance.get(
                                "fully_linked_category_mask", {}
                            )).get(category, 0)
                        )
                        for result in results
                    ),
                    len(results),
                    device,
                )
            )
        flattened_advantages = torch.tensor(
            flattened_advantage_values, dtype=torch.float32, device=device
        )
        flattened_trainable = torch.ones(
            len(flattened_advantage_values), dtype=torch.bool, device=device
        )
        advantage_mean, advantage_variance, _ = _global_moments(
            flattened_advantages, flattened_trainable, device
        )
        advantage_abs_mean, _, _ = _global_moments(
            flattened_advantages.abs(), flattened_trainable, device
        )
        global_trainable_trajectories = torch.tensor(
            int(trajectory_trainable.sum().item()), dtype=torch.int64, device=device
        )
        dist.all_reduce(global_trainable_trajectories, op=dist.ReduceOp.SUM)
        direct_writes = [_direct_write_counts(result) for result in results]
        direct_write_sums = {
            key: sum(item[key] for item in direct_writes)
            for key in ("raw", "validated", "rejected", "executed")
        }
        contract_retry_counts = [
            int((result.writer_outcome or {}).get("contract_retry_count") or 0)
            for result in results
        ]
        json_parse_retry_counts = [
            int((result.writer_outcome or {}).get("json_parse_retry_count") or 0)
            for result in results
        ]
        json_generation_attempt_counts = [
            int(
                (result.writer_outcome or {}).get(
                    "json_generation_attempt_count"
                )
                or 1
            )
            for result in results
        ]
        initial_contract_valid_count = sum(
            int(bool((result.writer_outcome or {}).get(
                "initial_fixed_slot_contract_valid"
            )))
            for result in results
        )
        initial_canonical_contract_valid_count = sum(
            int(bool((result.writer_outcome or {}).get(
                "initial_canonical_fixed_slot_contract_valid"
            )))
            for result in results
        )
        canonicalization_applied_count = sum(
            int(bool((result.writer_outcome or {}).get(
                "deterministic_canonicalization_applied"
            )))
            for result in results
        )
        final_contract_valid_count = sum(
            int(bool(result.fixed_slot_contract_valid)) for result in results
        )
        contract_recovered_count = sum(
            int(
                not bool((result.writer_outcome or {}).get(
                    "initial_fixed_slot_contract_valid"
                ))
                and bool(result.fixed_slot_contract_valid)
            )
            for result in results
        )
        duplicate_action_count = sum(
            len(
                (
                    result.duplicate_state_description_provenance
                    or {}
                ).get("matches")
                or []
            )
            for result in results
        )
        judge_execution_rows = [
            dict((result.judge or {}).get("execution") or {})
            for result in results
        ]
        judge_requested_categories = [
            set(row.get("requested_categories") or [])
            for row in judge_execution_rows
        ]
        judge_category_evaluation_count = sum(
            len(categories) for categories in judge_requested_categories
        )
        lazy_judge_skip_reasons = (
            "category_not_supervised",
            "teacher_requires_preservation",
            "policy_payload_credit_invalid",
            "slot_decision_keep",
            "no_executed_mutation",
            "duplicate_state_description",
            "category_execution_incomplete",
            "created_state_not_fully_selected",
        )
        lazy_judge_skip_counts = {
            reason: sum(
                str(skip_reason) == reason
                for row in judge_execution_rows
                for skip_reason in dict(
                    row.get("skipped_categories") or {}
                ).values()
            )
            for reason in lazy_judge_skip_reasons
        }
        reward_component_rows = [_reward_components(result) for result in results]
        required_score_values = torch.tensor(
            [
                float(item["required_update_score"] or 0.0)
                for item in reward_component_rows
            ],
            dtype=torch.float32,
            device=device,
        )
        required_score_mask = torch.tensor(
            [item["required_update_score"] is not None for item in reward_component_rows],
            dtype=torch.bool,
            device=device,
        )
        preservation_score_values = torch.tensor(
            [
                float(item["preservation_score"] or 0.0)
                for item in reward_component_rows
            ],
            dtype=torch.float32,
            device=device,
        )
        preservation_score_mask = torch.tensor(
            [item["preservation_score"] is not None for item in reward_component_rows],
            dtype=torch.bool,
            device=device,
        )
        required_score_mean, required_score_variance, required_score_count = (
            _global_moments(required_score_values, required_score_mask, device)
        )
        preservation_score_component_mean, _, preservation_score_count = (
            _global_moments(
                preservation_score_values,
                preservation_score_mask,
                device,
            )
        )
        required_update_complete_rate = _global_ratio(
            sum(
                int(bool(item["required_update_complete"]))
                for item in reward_component_rows
                if item["required_update_score"] is not None
            ),
            sum(
                int(item["required_update_score"] is not None)
                for item in reward_component_rows
            ),
            device,
        )
        accepted_epoch_positions = [
            scheduled.epoch_positions[position]
            for position in global_accepted_positions
        ]
        metrics = {
            "rollout_step": rollout_step,
            "optimizer_step": optimizer_step,
            "sample_ids": [
                candidate_batch[position]["sample_id"]
                for position in global_accepted_positions
            ],
            "epoch_position_start": min(accepted_epoch_positions),
            "epoch_position_end": max(accepted_epoch_positions),
            "candidate_epoch_position_start": scheduled.epoch_positions[0],
            "candidate_epoch_position_end": scheduled.epoch_positions[-1],
            "train/reward": _mean_across_ranks(float(rewards.sum()), len(results), device),
            "train/reward_valid": reward_mean,
            "train/reward_unmasked": reward_mean,
            "train/reward_variance_unmasked": reward_variance,
            "train/candidate_reward": candidate_reward_mean,
            "train/required_update_primary_score": required_score_mean,
            "train/required_update_primary_variance": required_score_variance,
            "train/required_update_primary_trajectory_count": required_score_count,
            "train/required_update_complete_rate": required_update_complete_rate,
            "train/preservation_score_component": preservation_score_component_mean,
            "train/preservation_score_component_trajectory_count": preservation_score_count,
            "train/unmasked_trajectory_count": unmasked_count,
            "train/full_reward": _mean_across_ranks(
                float(full_rewards.sum()), len(results), device
            ),
            "train/full_reward_valid": full_reward_mean,
            "train/full_reward_variance_valid": full_reward_variance,
            "train/material_reward_valid": material_reward_mean,
            "train/material_trajectory_count": material_count,
            "train/preservation_reward_valid": preservation_reward_mean,
            "train/preservation_trajectory_count": preservation_count,
            "train/character_reward": _mean_across_ranks(
                sum(result.scores.character for result in results), len(results), device
            ),
            "train/environment_reward": _mean_across_ranks(
                sum(result.scores.environment for result in results), len(results), device
            ),
            "train/noteworthy_reward": _mean_across_ranks(
                sum(result.scores.noteworthy for result in results), len(results), device
            ),
            "train/policy_valid_rate": _mean_across_ranks(
                sum(result.scores.policy_valid for result in results), len(results), device
            ),
            "train/downstream_valid_rate": _mean_across_ranks(
                sum(result.scores.downstream_valid for result in results), len(results), device
            ),
            "train/outcome_mask_rate": _mean_across_ranks(
                float(outcome_mask.sum()), len(results), device
            ),
            "train/trainable_trajectory_rate": _mean_across_ranks(
                float(trajectory_trainable.sum()), len(results), device
            ),
            "train/trainable_trajectory_count": int(
                global_trainable_trajectories.item()
            ),
            "train/kl_trajectory_count": int(global_selected.item()),
            "train/signal_group_count": int(signal_prompt_groups.item()),
            **{
                f"train/vector_unit_{name}_count": int(
                    unit_status_counts[index].item()
                )
                for index, name in enumerate(unit_status_names)
            },
            "train/dynamic_candidate_group_count": int(candidate_group_count.item()),
            "train/dynamic_accepted_group_count": args.batch_size,
            "train/dynamic_filtered_group_count": (
                int(candidate_group_count.item()) - args.batch_size
            ),
            "train/dynamic_acceptance_rate": (
                args.batch_size / int(candidate_group_count.item())
            ),
            **{
                f"train/dynamic_{name}_group_count": int(
                    dynamic_status_counts[index].item()
                )
                for index, name in enumerate(dynamic_status_names)
            },
            "train/advantage_mean": advantage_mean,
            "train/advantage_std": advantage_variance ** 0.5,
            "train/advantage_abs_mean": advantage_abs_mean,
            "train/group_difficulty_weighting_enabled": 0,
            "train/direct_raw_writes_per_trajectory": _mean_across_ranks(
                direct_write_sums["raw"], len(results), device
            ),
            "train/direct_validated_writes_per_trajectory": _mean_across_ranks(
                direct_write_sums["validated"], len(results), device
            ),
            "train/direct_rejected_writes_per_trajectory": _mean_across_ranks(
                direct_write_sums["rejected"], len(results), device
            ),
            "train/direct_executed_writes_per_trajectory": _mean_across_ranks(
                direct_write_sums["executed"], len(results), device
            ),
            "train/direct_validation_rate": _global_ratio(
                direct_write_sums["validated"], direct_write_sums["raw"], device
            ),
            "train/direct_execution_rate": _global_ratio(
                direct_write_sums["executed"], direct_write_sums["raw"], device
            ),
            "train/initial_fixed_slot_contract_valid_rate": _mean_across_ranks(
                initial_contract_valid_count, len(results), device
            ),
            "train/initial_canonical_fixed_slot_contract_valid_rate": (
                _mean_across_ranks(
                    initial_canonical_contract_valid_count, len(results), device
                )
            ),
            "train/deterministic_canonicalization_rate": _mean_across_ranks(
                canonicalization_applied_count, len(results), device
            ),
            "train/repair_completion_policy_credit_rate": 0.0,
            "train/fixed_slot_contract_retry_rate": _mean_across_ranks(
                sum(int(count > 0) for count in contract_retry_counts),
                len(results),
                device,
            ),
            "train/fixed_slot_contract_retry_count_mean": _mean_across_ranks(
                sum(contract_retry_counts), len(results), device
            ),
            "train/json_parse_retry_rate": _mean_across_ranks(
                sum(int(count > 0) for count in json_parse_retry_counts),
                len(results),
                device,
            ),
            "train/json_parse_retry_count_mean": _mean_across_ranks(
                sum(json_parse_retry_counts), len(results), device
            ),
            "train/json_generation_attempt_count_mean": _mean_across_ranks(
                sum(json_generation_attempt_counts), len(results), device
            ),
            "train/fixed_slot_contract_recovered_rate": _mean_across_ranks(
                contract_recovered_count, len(results), device
            ),
            "train/final_fixed_slot_contract_valid_rate": _mean_across_ranks(
                final_contract_valid_count, len(results), device
            ),
            "train/final_fixed_slot_contract_invalid_rate": _mean_across_ranks(
                len(results) - final_contract_valid_count, len(results), device
            ),
            "train/duplicate_state_descriptions_per_trajectory": (
                _mean_across_ranks(
                    duplicate_action_count,
                    len(results),
                    device,
                )
            ),
            "train/duplicate_state_description_action_rate": _global_ratio(
                duplicate_action_count,
                direct_write_sums["executed"],
                device,
            ),
            "train/shared_no_action_trajectory_rate": _mean_across_ranks(
                sum(int(result.shared_no_action) for result in results), len(results), device
            ),
            "train/infrastructure_mask_rate": _mean_across_ranks(
                sum(bool(result.infrastructure_error) for result in results), len(results), device
            ),
            "train/judge_category_evaluations_per_trajectory": _mean_across_ranks(
                judge_category_evaluation_count, len(results), device
            ),
            "train/judge_category_evaluation_rate": _global_ratio(
                judge_category_evaluation_count,
                len(results) * len(JUDGED_CATEGORIES),
                device,
            ),
            "train/judge_category_call_reduction_rate": 1.0 - _global_ratio(
                judge_category_evaluation_count,
                len(results) * len(JUDGED_CATEGORIES),
                device,
            ),
            **{
                f"train/{category}_judge_evaluation_rate": _global_ratio(
                    sum(
                        category in requested
                        for requested in judge_requested_categories
                    ),
                    len(results),
                    device,
                )
                for category in JUDGED_CATEGORIES
            },
            **{
                f"train/judge_lazy_skip_{reason}_rate": _global_ratio(
                    count,
                    len(results) * len(JUDGED_CATEGORIES),
                    device,
                )
                for reason, count in lazy_judge_skip_counts.items()
            },
            "train/reference_max_diff": reference_max_diff,
            "train/actor_reference_diff": actor_reference_diff,
            **category_metrics,
            "train/update_epochs": update_metrics,
            "time/rollout_step_seconds": time.time() - started,
        }
        if rank == 0:
            _write_jsonl(metrics_path, metrics)
        if rollout_step % args.save_frequency == 0:
            save_checkpoint(
                run_dir=args.run_dir, rollout_step=rollout_step,
                optimizer_step=optimizer_step, ddp=ddp, processor=processor,
                optimizer=optimizer, rank=rank, device=device,
                contract={
                    "batch_size": args.batch_size, "rollout_n": args.rollout_n,
                    "policy_update_epochs": args.policy_update_epochs,
                    "world_size": world_size, "schedule_sha256": schedule_sha,
                    "training_contract_version": TRAINING_CONTRACT_VERSION,
                },
            )
            if rank == 0:
                prune_transient_checkpoints(
                    args.run_dir, completed_step=rollout_step
                )
            dist.barrier()
        completed_step = rollout_step

    if completed_step == args.max_steps and rank == 0:
        (args.run_dir / "final_checkpoint.json").write_text(json.dumps({
            "rollout_step": args.max_steps,
            "checkpoint": f"checkpoints/step_{args.max_steps}",
            "note": (
                "No duplicate final adapter; the retained "
                f"step-{args.max_steps} checkpoint is final."
            ),
        }, indent=2), encoding="utf-8")
        (args.run_dir / "_SUCCESS").write_text(
            f"completed_rollout_steps={args.max_steps}\noptimizer_steps={optimizer_step}\n",
            encoding="utf-8",
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
