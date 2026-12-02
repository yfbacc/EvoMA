"""EvoMA retriever GRPO training with the Qwen3-VL-8B backbone."""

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

from training.shared.actor import TransformersSegmentActor
from training.shared.actor import _write_jsonl
from training.shared.identifiers import OVERFLOW_RULE, UNIQUE_OVERFLOW_RULE, training_fields
from training.shared.adapters import (
    _adapter_audit_logits, _verify_new_adapter,
)
from training.writer.train.grpo import (
    snapshot_old_logps, two_layer_grpo_segment_loss_sums,
)
from training.writer.train.resume import (
    reconcile_resume_artifacts,
)

from ..contracts import (
    CATEGORIES, CLIP_EPSILON, KL_COEFFICIENT, LEARNING_RATE,
    POLICY_UPDATE_EPOCHS, PROMPT_BATCH_SIZE, REWARD_VERSION, ROLLOUT_N,
    ROLLOUT_STEPS, SAVE_FREQUENCY, TRAINING_CONTRACT_VERSION,
    category_objective_masses, sanitize_policy_row, vector_group_advantages,
)
from ..data.sampler import build_rollout_schedule, extend_rollout_candidates
from ..runtime.trajectory import RetrieverTrajectory, execute_group
from .checkpoint import prune_after_success, save_checkpoint


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        sanitize_policy_row(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=ROLLOUT_STEPS)
    parser.add_argument("--stop-after-step", type=int)
    parser.add_argument("--batch-size", type=int, default=PROMPT_BATCH_SIZE)
    parser.add_argument("--rollout-n", type=int, default=ROLLOUT_N)
    parser.add_argument("--policy-update-epochs", type=int, default=POLICY_UPDATE_EPOCHS)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--kl-coefficient", type=float, default=KL_COEFFICIENT)
    parser.add_argument("--clip-epsilon", type=float, default=CLIP_EPSILON)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--retriever-max-tokens", type=int, default=512)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--dynamic-candidate-groups-per-rank", type=int, default=32)
    parser.add_argument("--save-frequency", type=int, default=SAVE_FREQUENCY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--distributed-timeout-hours", type=float, default=36.0)
    parser.add_argument("--resume-checkpoint", type=Path)
    return parser.parse_args()


def _validate(args: argparse.Namespace) -> int:
    stop = args.max_steps if args.stop_after_step is None else args.stop_after_step
    if (
        args.max_steps != 25
        or stop not in {1, 5, 10, 15, 20, 25}
        or stop > args.max_steps
        or args.batch_size != 16
        or args.rollout_n != 8
        or args.policy_update_epochs != 2
        or args.learning_rate != 2e-5
        or args.kl_coefficient != 0.01
        or args.clip_epsilon != 0.2
        or args.temperature != 1.0
        or args.top_p != 0.95
        or args.save_frequency != 1
    ):
        raise ValueError(
            "retriever is fixed to 25 steps (early stop at step 1 or a five-step milestone), B16/N8, "
            "epochs2, lr2e-5, KL.01, clip.2, T1/top_p.95, save1"
        )
    return stop


def _mean(value_sum: float, count: float, device: torch.device) -> float:
    tensor = torch.tensor([value_sum, count], dtype=torch.float64, device=device)
    dist.all_reduce(tensor)
    return float((tensor[0] / tensor[1]).item()) if tensor[1].item() else 0.0


def _moments(
    value_sum: float, square_sum: float, count: float, device: torch.device,
) -> tuple[float, float, int]:
    tensor = torch.tensor(
        [value_sum, square_sum, count], dtype=torch.float64, device=device
    )
    dist.all_reduce(tensor)
    total = int(tensor[2].item())
    if not total:
        return 0.0, 0.0, 0
    mean = float((tensor[0] / tensor[2]).item())
    variance = max(0.0, float((tensor[1] / tensor[2]).item()) - mean * mean)
    return mean, variance, total


def _sum(value: float, device: torch.device) -> float:
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    dist.all_reduce(tensor)
    return float(tensor.item())


def _group_vector(group: list[RetrieverTrajectory]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    return vector_group_advantages(
        [item.layer_rewards for item in group],
        [item.layer_valid_masks for item in group],
        target_slots=group[0].target_slots,
        supervision_mask=group[0].category_supervision_mask,
    )


def _audit(path: Path, result: RetrieverTrajectory, metadata: dict[str, Any]) -> None:
    _write_jsonl(path, {**result.audit_dict(), "dynamic_sampling": metadata})


def main() -> None:
    args = _parse_args()
    stop_after_step = _validate(args)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(
        "nccl", timeout=timedelta(hours=args.distributed_timeout_hours)
    )
    rank, world_size = dist.get_rank(), dist.get_world_size()
    if world_size not in {4, 8}:
        raise ValueError(f"retriever training requires 4 or 8 GPUs, got {world_size}")
    candidate_capacity = args.dynamic_candidate_groups_per_rank * world_size
    if args.batch_size % world_size or candidate_capacity not in {128, 256, 512}:
        raise ValueError(
            "B must divide world size and dynamic candidate capacity must be "
            "128, 256, or 512"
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
        model = PeftModel.from_pretrained(
            base, str(args.resume_checkpoint), is_trainable=True
        )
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

    rows = _load_jsonl(args.train_jsonl)
    if len(rows) < 128:
        raise ValueError(f"dynamic sampling needs at least 128 train rows, got {len(rows)}")
    schedule = build_rollout_schedule(
        dataset_size=len(rows), batch_size=128, steps=args.max_steps, seed=args.seed
    )
    schedule_payload = [list(item.indices) for item in schedule]
    schedule_sha = hashlib.sha256(json.dumps(
        schedule_payload, separators=(",", ":")
    ).encode()).hexdigest()
    resume_step = 0
    optimizer_step = 0
    resume_candidate_capacity = candidate_capacity
    if args.resume_checkpoint:
        state = json.loads(
            (args.resume_checkpoint / "trainer_state.json").read_text(encoding="utf-8")
        )
        state = training_fields(state)
        resume_step = int(state["rollout_step"])
        for key, expected in {
            "training_contract_version": TRAINING_CONTRACT_VERSION,
            "reward_version": REWARD_VERSION,
            "world_size": world_size,
            "schedule_sha256": schedule_sha,
        }.items():
            if state.get(key) != expected:
                raise ValueError(f"resume checkpoint {key} mismatch")
        # Older shared-format checkpoints may not carry these fields. Treat a
        # missing value as the original 128 capacity. A checkpoint that records
        # a larger search budget may not be resumed with a smaller one; the
        # launcher starts at 256 and permits only the audited 256 -> 512
        # recovery. Expansion changes only the overflow search budget; the
        # frozen first-128 prefix and B16 acceptance rule are unchanged.
        resume_candidate_capacity = int(
            state.get("dynamic_candidate_capacity", 128)
        )
        if resume_candidate_capacity not in {128, 256, 512}:
            raise ValueError("resume checkpoint dynamic_candidate_capacity mismatch")
        if candidate_capacity < resume_candidate_capacity:
            raise ValueError("candidate capacity may not shrink across resume")
        if "dynamic_candidate_overflow" in state:
            allowed_overflow = (
                {None}
                if resume_candidate_capacity == 128
                else {UNIQUE_OVERFLOW_RULE, OVERFLOW_RULE}
            )
            if state["dynamic_candidate_overflow"] not in allowed_overflow:
                raise ValueError("resume checkpoint dynamic_candidate_overflow mismatch")
        if not 0 < resume_step < stop_after_step:
            raise ValueError("resume step must be positive and before stop-after-step")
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
        config = {
            **{key: str(value) if isinstance(value, Path) else value
               for key, value in vars(args).items()},
            "world_size": world_size,
            "training_contract_version": TRAINING_CONTRACT_VERSION,
            "reward_version": REWARD_VERSION,
            "schedule_sha256": schedule_sha,
            "fresh_retriever_lora": not bool(args.resume_checkpoint),
            "upstream_writer_adapter_loaded_into_actor": False,
            "raw_base_reference": True,
            "resume_candidate_capacity": resume_candidate_capacity,
            "candidate_capacity_expanded_on_resume": (
                resume_candidate_capacity < candidate_capacity
            ),
            "initialization_audit": initialization_audit,
        }
        (args.run_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (args.run_dir / "rollout_schedule.json").write_text(json.dumps({
            "seed": args.seed, "sha256": schedule_sha,
            "base_candidate_groups_per_step": 128,
            "candidate_capacity": candidate_capacity,
            "overflow_preserves_base_prefix": True,
            "steps": [{
                "step": item.step,
                "sample_ids": [rows[index]["sample_id"] for index in item.indices],
                "epoch_positions": list(item.epoch_positions),
            } for item in schedule],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    dist.barrier()

    metrics_path = args.run_dir / "logs/metrics.jsonl"
    reference_checked = bool(args.resume_checkpoint)
    completed_step = resume_step
    for rollout_step in range(resume_step + 1, stop_after_step + 1):
        started = time.time()
        candidate_indices = extend_rollout_candidates(
            schedule[rollout_step - 1].indices,
            dataset_size=len(rows), capacity=candidate_capacity,
            seed=args.seed, step=rollout_step,
        )
        batch = [rows[index] for index in candidate_indices]
        local_positions = list(range(rank, candidate_capacity, world_size))
        accepted_groups: list[list[RetrieverTrajectory]] = []
        accepted_metadata: list[dict[str, Any]] = []
        local_status: Counter[str] = Counter()
        candidate_count = 0
        reward_sum = 0.0
        reward_count = 0
        candidate_schema_valid = 0
        candidate_token_credit_valid = 0
        paths = {
            "accepted": args.run_dir / f"logs/trajectories/step_{rollout_step:04d}_rank_{rank}.jsonl",
            "filtered": args.run_dir / f"logs/filtered_trajectories/step_{rollout_step:04d}_rank_{rank}.jsonl",
            "dynamic": args.run_dir / f"logs/dynamic_sampling/step_{rollout_step:04d}_rank_{rank}.jsonl",
        }
        for path in paths.values():
            path.unlink(missing_ok=True)
        global_accepted = 0
        for ordinal, position in enumerate(local_positions):
            row = batch[position]
            shared_lock = asyncio.Lock()
            actors = []
            for _ in range(args.rollout_n):
                actor = TransformersSegmentActor(
                    model=ddp, processor=processor, device=device,
                    do_sample=True, temperature=args.temperature, top_p=args.top_p,
                )
                actor._lock = shared_lock
                actors.append(actor)
            group = asyncio.run(execute_group(
                row, actors, max_new_tokens=args.retriever_max_tokens
            ))
            candidate_count += 1
            advantages, unit_status = _group_vector(group)
            signal = any(value == "normalize" for value in unit_status.values())
            status = "vector_signal" if signal else "no_vector_signal"
            local_status[status] += 1
            reward_sum += sum(item.scalar_reward for item in group)
            reward_count += len(group)
            candidate_schema_valid += sum(item.parsed.valid for item in group)
            candidate_token_credit_valid += sum(
                item.token_credit is not None for item in group
            )
            eligible = torch.tensor(int(signal), dtype=torch.int64, device=device)
            gathered = [torch.empty_like(eligible) for _ in range(world_size)]
            dist.all_gather(gathered, eligible)
            eligible_ranks = [index for index, value in enumerate(gathered) if value.item()]
            remaining = args.batch_size - global_accepted
            selected_ranks = set(eligible_ranks[:remaining])
            accepted = signal and rank in selected_ranks
            global_accepted += min(remaining, len(eligible_ranks))
            if signal and not accepted:
                local_status["surplus_signal"] += 1
            metadata = {
                "accepted": accepted,
                "status": status if accepted or not signal else "surplus_signal",
                "unit_status": unit_status,
                "candidate_ordinal": ordinal,
                "origin_rank": rank,
                "batch_position": position,
                "sample_id": row["sample_id"],
                "advantages": advantages if accepted else None,
            }
            _write_jsonl(paths["dynamic"], {
                key: value for key, value in metadata.items() if key != "advantages"
            })
            if accepted:
                accepted_groups.append(group)
                accepted_metadata.append(metadata)
                for result in group:
                    _audit(paths["accepted"], result, {
                        key: value for key, value in metadata.items() if key != "advantages"
                    })
            else:
                for result in group:
                    _audit(paths["filtered"], result, {
                        key: value for key, value in metadata.items() if key != "advantages"
                    })
            if global_accepted >= args.batch_size:
                break

        total = torch.tensor(len(accepted_groups), dtype=torch.int64, device=device)
        dist.all_reduce(total)
        if total.item() != args.batch_size:
            raise RuntimeError(
                "dynamic sampling exhausted "
                f"{candidate_capacity} candidates with {total.item()} signal groups"
            )
        gathered_payload: list[Any] = [None] * world_size
        dist.all_gather_object(
            gathered_payload,
            list(zip(accepted_metadata, accepted_groups, strict=True)),
        )
        global_payload = sorted(
            [item for payload in gathered_payload for item in payload],
            key=lambda item: (item[0]["candidate_ordinal"], item[0]["origin_rank"]),
        )
        groups_per_rank = args.batch_size // world_size
        assigned = global_payload[rank * groups_per_rank:(rank + 1) * groups_per_rank]
        if len(assigned) != groups_per_rank:
            raise RuntimeError("uneven redistributed DDP rollout buffer")
        groups = [item[1] for item in assigned]
        metadata_rows = [item[0] for item in assigned]
        results = [item for group in groups for item in group]
        segments = [item.segment for item in results]
        old_logps = snapshot_old_logps(ddp, processor, device, segments)
        terms_by_result: list[list[dict[str, Any]]] = [[] for _ in results]
        statuses: Counter[str] = Counter()
        detailed_statuses: Counter[str] = Counter()
        advantage_values: list[float] = []
        signal_group_count = 0
        cursor = 0
        for group, metadata in zip(groups, metadata_rows, strict=True):
            advantages, unit_status = _group_vector(group)
            signal_group_count += int(any(
                value == "normalize" for value in unit_status.values()
            ))
            masses = category_objective_masses(
                group[0].target_slots, group[0].category_supervision_mask
            )
            statuses.update(unit_status.values())
            detailed_statuses.update(
                f"{unit}.{status}" for unit, status in unit_status.items()
            )
            for local_index, result in enumerate(group):
                if result.token_credit is None:
                    continue
                for category in CATEGORIES:
                    sampled_select = (
                        result.parsed.valid
                        and result.parsed.slots[category]["decision"] == "SELECT"
                    )
                    for layer in ("gate", "payload"):
                        if unit_status[f"{category}.{layer}"] != "normalize":
                            continue
                        if not result.layer_valid_masks[category][layer]:
                            continue
                        fraction = 0.5 if sampled_select else (
                            1.0 if layer == "gate" else 0.0
                        )
                        objective_mass = masses[category] * fraction
                        if objective_mass <= 0.0:
                            continue
                        terms_by_result[cursor + local_index].append({
                            "category": category,
                            "layer": layer,
                            "advantage": advantages[local_index][category][layer],
                            "objective_mass": objective_mass,
                            "token_mask": result.token_credit.mask(category, layer),
                        })
                        advantage_values.append(
                            float(advantages[local_index][category][layer])
                        )
            cursor += len(group)

        status_names = (
            "normalize", "all_success", "all_failure", "insufficient",
            "zero_variance",
        )
        detailed_status_keys = [
            f"{category}.{layer}.{status}"
            for category in CATEGORIES
            for layer in ("gate", "payload")
            for status in status_names
        ]
        detailed_status_tensor = torch.tensor(
            [detailed_statuses[key] for key in detailed_status_keys],
            dtype=torch.int64, device=device,
        )
        dist.all_reduce(detailed_status_tensor)
        global_detailed_statuses = {
            key: int(detailed_status_tensor[index].item())
            for index, key in enumerate(detailed_status_keys)
        }
        global_statuses = {
            status: sum(
                global_detailed_statuses[f"{category}.{layer}.{status}"]
                for category in CATEGORIES for layer in ("gate", "payload")
            )
            for status in status_names
        }
        advantage_mean, advantage_variance, advantage_count = _moments(
            sum(advantage_values),
            sum(value * value for value in advantage_values),
            len(advantage_values), device,
        )
        advantage_abs_mean = _mean(
            sum(abs(value) for value in advantage_values),
            len(advantage_values), device,
        )

        completion_tokens = torch.tensor(
            sum(len(segment.response_ids) for segment in segments),
            dtype=torch.float64, device=device,
        )
        dist.all_reduce(completion_tokens)
        global_completion_tokens = float(completion_tokens.item())
        updates: list[dict[str, float]] = []
        for policy_epoch in range(args.policy_update_epochs):
            optimizer.zero_grad(set_to_none=True)
            details_rows: list[dict[str, float]] = []
            for index, segment in enumerate(segments):
                sync = contextlib.nullcontext() if index == len(segments) - 1 else ddp.no_sync()
                with sync:
                    policy_sum, kl_sum, details = two_layer_grpo_segment_loss_sums(
                        ddp, processor, device, segment,
                        old_logp=old_logps[index],
                        policy_terms=terms_by_result[index],
                        clip_epsilon=args.clip_epsilon,
                        kl_coefficient=args.kl_coefficient,
                    )
                    loss = world_size * (
                        policy_sum / (args.batch_size * args.rollout_n)
                        + kl_sum / global_completion_tokens
                    )
                    loss.backward()
                details_rows.append(details)
            grad_norm = float(torch.nn.utils.clip_grad_norm_([
                parameter for parameter in ddp.parameters() if parameter.requires_grad
            ], 1.0).item())
            optimizer.step()
            optimizer_step += 1
            dist.barrier()
            updates.append({
                "policy_epoch": float(policy_epoch),
                "grad_norm": _mean(grad_norm, 1.0, device),
                "kl_mean": _mean(
                    sum(item["kl_mean"] * item["token_count"] for item in details_rows),
                    sum(item["token_count"] for item in details_rows), device,
                ),
                "policy_loss": _mean(
                    sum(item["policy_loss"] for item in details_rows),
                    len(details_rows), device,
                ),
                "loss": _mean(
                    sum(item["loss"] for item in details_rows),
                    len(details_rows), device,
                ),
                "sampled_entropy": _mean(
                    sum(item["sampled_entropy"] * item["token_count"]
                        for item in details_rows),
                    sum(item["token_count"] for item in details_rows), device,
                ),
                "ratio_mean": _mean(
                    sum(item["ratio_mean"] * item["token_count"]
                        for item in details_rows),
                    sum(item["token_count"] for item in details_rows), device,
                ),
                "ratio_outside_fraction": _mean(
                    sum(item["ratio_outside_fraction"] * item["token_count"]
                        for item in details_rows),
                    sum(item["token_count"] for item in details_rows), device,
                ),
                "policy_ratio_mean": _mean(
                    sum(item["policy_ratio_mean"] * item["policy_token_count"]
                        for item in details_rows),
                    sum(item["policy_token_count"] for item in details_rows), device,
                ),
                "clip_fraction": _mean(
                    sum(item["clip_fraction"] * item["policy_token_count"]
                        for item in details_rows),
                    sum(item["policy_token_count"] for item in details_rows), device,
                ),
                "policy_ratio_outside_fraction": _mean(
                    sum(item["policy_ratio_outside_fraction"]
                        * item["policy_token_count"] for item in details_rows),
                    sum(item["policy_token_count"] for item in details_rows), device,
                ),
                "policy_token_fraction": _mean(
                    sum(item["policy_token_count"] for item in details_rows),
                    sum(item["token_count"] for item in details_rows), device,
                ),
                "policy_unit_count": _sum(
                    sum(item["policy_unit_count"] for item in details_rows), device,
                ),
                "policy_objective_mass": _sum(
                    sum(item["policy_objective_mass"] for item in details_rows), device,
                ),
            })

        reference_max_diff = actor_reference_diff = 0.0
        if not reference_checked:
            actor_logits, current_reference = _adapter_audit_logits(
                ddp.module, processor, device
            )
            reference_max_diff = float(
                (current_reference - reference_fingerprint).abs().max().item()
            )
            actor_reference_diff = float(
                (actor_logits - current_reference).abs().max().item()
            )
            if reference_max_diff > 1e-5:
                raise RuntimeError("raw-base KL reference changed")
            reference_checked = True

        dynamic_status_names = ("vector_signal", "no_vector_signal", "surplus_signal")
        status_tensor = torch.tensor(
            [local_status[name] for name in dynamic_status_names],
            dtype=torch.int64, device=device
        )
        candidate_tensor = torch.tensor(candidate_count, dtype=torch.int64, device=device)
        dist.all_reduce(status_tensor)
        dist.all_reduce(candidate_tensor)
        category_metrics: dict[str, float | int] = {}
        for category in CATEGORIES:
            supervised = [
                item for item in results
                if int(item.category_supervision_mask[category])
            ]
            valid_decisions = [item for item in supervised if item.parsed.valid]
            category_metrics[f"train/{category}_teacher_select_rate"] = (
                _mean(
                    sum(item.target_slots[category]["decision"] == "SELECT"
                        for item in supervised),
                    len(supervised), device,
                )
            )
            category_metrics[f"train/{category}_sampled_select_rate"] = (
                _mean(
                    sum(item.parsed.slots[category]["decision"] == "SELECT"
                        for item in valid_decisions),
                    len(valid_decisions), device,
                )
            )
            for layer in ("gate", "payload"):
                values = [
                    item.layer_rewards[category][layer]
                    for item in results
                    if item.layer_valid_masks[category][layer]
                ]
                mean, variance, count = _moments(
                    sum(values), sum(value * value for value in values),
                    len(values), device,
                )
                category_metrics[f"train/{category}_{layer}_reward"] = mean
                category_metrics[f"train/{category}_{layer}_reward_variance"] = variance
                category_metrics[f"train/{category}_{layer}_trajectory_count"] = count
                category_metrics[f"train/{category}_{layer}_success_rate"] = (
                    (mean + 1.0) / 2.0 if count else 0.0
                )

        accepted_trajectory_count = len(results)
        trainable_trajectory_count = sum(bool(terms) for terms in terms_by_result)
        token_credit_valid_count = sum(
            item.token_credit is not None for item in results
        )
        global_candidate_count = int(candidate_tensor.item())
        candidate_trajectory_count = reward_count
        metrics = {
            "rollout_step": rollout_step,
            "optimizer_step": optimizer_step,
            "sample_ids": [item[0]["sample_id"] for item in global_payload],
            "train/reward": _mean(
                sum(item.scalar_reward for item in results), len(results), device
            ),
            "train/full_reward": _mean(
                sum(item.full_reward for item in results), len(results), device
            ),
            "train/schema_valid_rate": _mean(
                sum(item.parsed.valid for item in results), len(results), device
            ),
            "train/final_fixed_slot_contract_invalid_rate": _mean(
                sum(not item.parsed.valid for item in results), len(results), device
            ),
            "train/fixed_slot_contract_retry_rate": 0.0,
            "train/fixed_slot_contract_retry_count_mean": 0.0,
            "train/token_credit_valid_trajectory_rate": _mean(
                token_credit_valid_count, accepted_trajectory_count, device
            ),
            "train/trainable_trajectory_rate": _mean(
                trainable_trajectory_count, accepted_trajectory_count, device
            ),
            "train/candidate_reward": _mean(reward_sum, reward_count, device),
            "train/candidate_schema_valid_rate": _mean(
                candidate_schema_valid, candidate_trajectory_count, device
            ),
            "train/candidate_token_credit_valid_trajectory_rate": _mean(
                candidate_token_credit_valid, candidate_trajectory_count, device
            ),
            "train/dynamic_candidate_group_count": global_candidate_count,
            "train/dynamic_accepted_group_count": args.batch_size,
            "train/dynamic_filtered_group_count": global_candidate_count - args.batch_size,
            "train/dynamic_acceptance_rate": (
                args.batch_size / global_candidate_count if global_candidate_count else 0.0
            ),
            **{
                f"train/dynamic_{name}_group_count": int(status_tensor[index].item())
                for index, name in enumerate(dynamic_status_names)
            },
            "train/signal_group_count": int(_sum(signal_group_count, device)),
            "train/advantage_count": advantage_count,
            "train/advantage_mean": advantage_mean,
            "train/advantage_std": advantage_variance ** 0.5,
            "train/advantage_abs_mean": advantage_abs_mean,
            **{
                f"train/vector_unit_{status}_count": global_statuses[status]
                for status in status_names
            },
            # Compatibility alias used by historical monitoring tables.
            "train/vector_unit_signal_count": global_statuses["normalize"],
            "train/vector_unit_all_failure_skip_count": global_statuses["all_failure"],
            **{
                f"train/vector_{category}_{layer}_{status}_count":
                    global_detailed_statuses[f"{category}.{layer}.{status}"]
                for category in CATEGORIES
                for layer in ("gate", "payload")
                for status in status_names
            },
            **category_metrics,
            "train/reference_max_diff": reference_max_diff,
            "train/actor_reference_diff": actor_reference_diff,
            "train/update_epochs": updates,
            "time/rollout_step_seconds": time.time() - started,
        }
        if rank == 0:
            _write_jsonl(metrics_path, metrics)
        save_checkpoint(
            run_dir=args.run_dir, rollout_step=rollout_step,
            optimizer_step=optimizer_step, ddp=ddp, processor=processor,
            optimizer=optimizer, rank=rank, device=device,
            contract={
                "batch_size": args.batch_size,
                "rollout_n": args.rollout_n,
                "policy_update_epochs": args.policy_update_epochs,
                "world_size": world_size,
                "schedule_sha256": schedule_sha,
                "dynamic_candidate_capacity": candidate_capacity,
                "dynamic_candidate_overflow": (
                    OVERFLOW_RULE if candidate_capacity > 128 else None
                ),
            },
        )
        if rank == 0:
            prune_after_success(args.run_dir, completed_step=rollout_step)
        dist.barrier()
        completed_step = rollout_step

    if rank == 0 and completed_step == args.max_steps:
        (args.run_dir / "final_checkpoint.json").write_text(json.dumps({
            "rollout_step": args.max_steps,
            "checkpoint": f"checkpoints/step_{args.max_steps}",
            "retained_milestones": [5, 10, 15, 20, 25],
        }, indent=2), encoding="utf-8")
        (args.run_dir / "_SUCCESS").write_text(
            f"completed_rollout_steps={args.max_steps}\noptimizer_steps={optimizer_step}\n",
            encoding="utf-8",
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
