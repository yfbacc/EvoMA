"""Atomic per-step checkpoints with latest-plus-milestone retention."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.distributed as dist

from ..contracts import MILESTONES, REWARD_VERSION, TRAINING_CONTRACT_VERSION


def checkpoint_path(run_dir: Path, step: int) -> Path:
    if step <= 0:
        raise ValueError("checkpoint step must be positive")
    return run_dir / "checkpoints" / f"step_{step}"


def save_checkpoint(
    *, run_dir: Path, rollout_step: int, optimizer_step: int, ddp: Any,
    processor: Any, optimizer: Any, rank: int, device: torch.device,
    contract: Mapping[str, Any],
) -> Path:
    path = checkpoint_path(run_dir, rollout_step)
    if rank == 0:
        path.mkdir(parents=True, exist_ok=True)
        (path / "_SUCCESS").unlink(missing_ok=True)
        ddp.module.save_pretrained(path)
        processor.save_pretrained(path)
        torch.save(optimizer.state_dict(), path / "optimizer.pt")
        (path / "trainer_state.json").write_text(json.dumps({
            "rollout_step": rollout_step,
            "optimizer_step": optimizer_step,
            "training_contract_version": TRAINING_CONTRACT_VERSION,
            "reward_version": REWARD_VERSION,
            **dict(contract),
        }, indent=2), encoding="utf-8")
    dist.barrier()
    torch.save({
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
    }, path / f"rng_state_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        (path / "_SUCCESS").write_text("complete\n", encoding="utf-8")
    dist.barrier()
    return path


def prune_after_success(run_dir: Path, *, completed_step: int) -> list[Path]:
    """Delete only complete non-milestone checkpoints older than the latest."""

    latest = checkpoint_path(run_dir, completed_step).resolve()
    root = (run_dir / "checkpoints").resolve()
    if latest.parent != root or not (latest / "_SUCCESS").is_file():
        raise RuntimeError("refusing prune before the latest checkpoint is durable")
    removed: list[Path] = []
    for path in root.glob("step_*"):
        try:
            step = int(path.name.removeprefix("step_"))
        except ValueError:
            continue
        if path.resolve() == latest or step in MILESTONES:
            continue
        if step < completed_step and (path / "_SUCCESS").is_file():
            shutil.rmtree(path)
            removed.append(path)
    return removed
