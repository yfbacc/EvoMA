"""Atomic checkpoint completion and latest-plus-milestones retention."""

from __future__ import annotations

import json
import random
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch.nn.parallel import DistributedDataParallel

def _checkpoint_path(run_dir: Path, step: int) -> Path:
    if step <= 0:
        raise ValueError("checkpoint step must be positive")
    return run_dir / "checkpoints" / f"step_{step}"


def save_checkpoint(
    *, run_dir: Path, rollout_step: int, optimizer_step: int,
    ddp: "DistributedDataParallel", processor: Any,
    optimizer: "torch.optim.Optimizer", rank: int, device: "torch.device",
    contract: dict[str, Any],
) -> Path:
    import torch
    import torch.distributed as dist
    from ..contracts import REWARD_VERSION, TRAINING_CONTRACT_VERSION

    checkpoint = _checkpoint_path(run_dir, rollout_step)
    if rank == 0:
        checkpoint.mkdir(parents=True, exist_ok=True)
        (checkpoint / "_SUCCESS").unlink(missing_ok=True)
        ddp.module.save_pretrained(checkpoint)
        processor.save_pretrained(checkpoint)
        torch.save(optimizer.state_dict(), checkpoint / "optimizer.pt")
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({
                "rollout_step": rollout_step,
                "optimizer_step": optimizer_step,
                "training_contract_version": TRAINING_CONTRACT_VERSION,
                "reward_version": REWARD_VERSION,
                **contract,
            }, ensure_ascii=False, indent=2), encoding="utf-8",
        )
    dist.barrier()
    torch.save({
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(device),
    }, checkpoint / f"rng_state_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        (checkpoint / "_SUCCESS").write_text("complete\n", encoding="utf-8")
    dist.barrier()
    return checkpoint


def prune_transient_checkpoints(
    run_dir: Path,
    *,
    completed_step: int,
    permanent_steps: tuple[int, ...] | None = None,
) -> list[Path]:
    """Keep the new checkpoint and permanent milestones; remove older transients.

    This is intentionally called only after ``save_checkpoint`` has written the
    new checkpoint's ``_SUCCESS`` marker.  A failed save therefore cannot delete
    the last resumable checkpoint.
    """

    from ..contracts import PERMANENT_CHECKPOINT_STEPS

    if completed_step <= 0:
        raise ValueError("completed checkpoint step must be positive")
    root = (run_dir / "checkpoints").resolve()
    current = _checkpoint_path(run_dir, completed_step)
    if not current.is_dir() or not (current / "_SUCCESS").is_file():
        raise RuntimeError(
            "refusing to prune before the new checkpoint is complete: "
            f"{current}"
        )
    permanent = frozenset(
        PERMANENT_CHECKPOINT_STEPS if permanent_steps is None else permanent_steps
    )
    candidates: list[tuple[int, Path]] = []
    for target in root.iterdir():
        match = re.fullmatch(r"step_([1-9][0-9]*)", target.name)
        if match is None:
            continue
        target_step = int(match.group(1))
        if target_step >= completed_step or target_step in permanent:
            continue
        resolved = target.resolve()
        if resolved.parent != root:
            raise RuntimeError(f"refusing unsafe checkpoint prune target: {target}")
        # Resume reconciliation owns incomplete checkpoints.  Never let routine
        # retention turn a partial write into an unrecoverable deletion.
        if not target.is_dir() or not (target / "_SUCCESS").is_file():
            continue
        candidates.append((target_step, target))

    removed: list[Path] = []
    for _, target in sorted(candidates):
        shutil.rmtree(target)
        removed.append(target)
    return removed


def prune_previous_transient(run_dir: Path, *, completed_step: int) -> Path | None:
    """Backward-compatible wrapper returning the newest removed checkpoint."""

    removed = prune_transient_checkpoints(
        run_dir, completed_step=completed_step
    )
    return removed[-1] if removed else None
