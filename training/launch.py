"""Launch one EvoMA training stage with its published experiment parameters."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


TRAINING = Path(__file__).resolve().parent


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in {"writer", "retriever"}:
        raise SystemExit("Usage: python -m training.launch {writer,retriever} [options]")
    stage = sys.argv[1]
    writer = stage == "writer"
    parser = argparse.ArgumentParser(prog=f"scripts/train_{stage}.sh", description=__doc__)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"),
                        help="Local dataset snapshot, also settable through DATA_ROOT")
    parser.add_argument("--base-model", default=os.environ.get("BASE_MODEL"),
                        help="Local Qwen3-VL-8B model snapshot or Hugging Face model ID (BASE_MODEL)")
    parser.add_argument("--run-dir", type=Path, default=os.environ.get("RUN_DIR"),
                        help="Output directory for this training run (RUN_DIR)")
    parser.add_argument("--gpus", type=int, choices=[4, 8], default=4,
                        help="Number of local GPUs, paper default 4")
    parser.add_argument("--resume-checkpoint", type=Path, help="Completed training checkpoint")
    parser.add_argument("--stop-after-step", type=int, help="Stop after the first rollout or a five-step milestone")
    parser.add_argument("--train-jsonl", type=Path, help="Override stage-specific train.jsonl")
    if writer:
        parser.add_argument("--teacher-jsonl", type=Path, help="Override writer/teacher/train.jsonl")
    else:
        parser.add_argument("--candidate-budget", type=int, choices=[256, 512], default=256,
                            help="Global retrieval candidate budget; 512 reproduces the recovery run")
    args = parser.parse_args(sys.argv[2:])
    if not args.data_root or not args.run_dir:
        parser.error("--data-root and --run-dir (or DATA_ROOT and RUN_DIR) are required")
    import yaml

    config_path = TRAINING / stage / "configs" / f"{stage}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    stage_cfg = config["rollout" if writer else "grpo"]
    root = args.data_root.expanduser().resolve()
    dataset = root / (config["data"]["policy_root"] if writer else config["dataset"])
    records = args.train_jsonl or dataset / "train.jsonl"
    teacher = (args.teacher_jsonl or root / config["data"]["reward_teacher_root"] / "train.jsonl") if writer else None
    for file in (records, teacher):
        if file is not None and not file.is_file():
            parser.error(f"Input file is missing: {file}")
    milestones = range(5, stage_cfg["rollout_steps"] + 1, 5)
    if args.stop_after_step not in (None, 1) and args.stop_after_step not in milestones:
        parser.error("--stop-after-step must be 1 or a five-step milestone for this stage")
    if writer and not os.environ.get("DASHSCOPE_API_KEY"):
        parser.error("DASHSCOPE_API_KEY is required for the writer's semantic text judge")
    run_dir = args.run_dir.expanduser().resolve()
    if args.resume_checkpoint and not (args.resume_checkpoint / "_SUCCESS").is_file():
        parser.error(f"Incomplete resume checkpoint: {args.resume_checkpoint}")
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume_checkpoint:
        parser.error(f"Use a fresh output directory or pass --resume-checkpoint: {run_dir}")
    optimizer = config["optimizer"] if writer else stage_cfg
    initialization = config["initialization" if writer else "actor"]
    model = args.base_model or (initialization["base_model"] if writer else config["base_model"])
    flags = {
        "base-model-path": model, "train-jsonl": records.resolve(), "run-dir": run_dir,
        "max-steps": stage_cfg["rollout_steps"], "batch-size": stage_cfg["prompt_batch_size"],
        "rollout-n": stage_cfg["samples_per_prompt" if writer else "rollouts_per_prompt"],
        "policy-update-epochs": optimizer["policy_update_epochs"],
        "learning-rate": optimizer["learning_rate"],
        "kl-coefficient": optimizer["raw_base_kl_beta" if writer else "kl_coefficient"],
        "clip-epsilon": optimizer["clip_epsilon"], "temperature": stage_cfg["temperature"],
        "top-p": stage_cfg["top_p"], "lora-rank": initialization["lora_rank"],
        "lora-alpha": initialization["lora_alpha"],
        "dynamic-candidate-groups-per-rank": (128 if writer else args.candidate_budget) // args.gpus,
    }
    if writer:
        flags["teacher-jsonl"] = teacher.resolve()
    else:
        flags["retriever-max-tokens"] = stage_cfg["max_new_tokens"]
    if args.resume_checkpoint:
        flags["resume-checkpoint"] = args.resume_checkpoint.resolve()
    if args.stop_after_step:
        flags["stop-after-step"] = args.stop_after_step
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc-per-node={args.gpus}", "-m", f"training.{stage}.train.main"]
    for key, value in flags.items():
        command.extend([f"--{key}", str(value)])
    os.environ["DATA_ROOT"] = str(root)
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
