"""Reconcile run artifacts with the last durable checkpoint before resuming."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any


_TRAJECTORY_RE = re.compile(r"step_(\d+)_rank_\d+\.jsonl$")
_DYNAMIC_RE = re.compile(r"step_(\d+)_rank_\d+\.jsonl$")
_REVIEW_RE = re.compile(r"step_(\d+)_review\.json$")
_WORKSPACE_RE = re.compile(r"step(\d+)$")
_CHECKPOINT_RE = re.compile(r"step_(\d+)$")


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _step_from_name(path: Path, pattern: re.Pattern[str]) -> int | None:
    match = pattern.fullmatch(path.name)
    return int(match.group(1)) if match else None


def reconcile_resume_artifacts(run_dir: Path, *, resume_step: int) -> dict[str, Any]:
    """Discard observations newer than ``resume_step`` and deduplicate metrics.

    A scheduler preemption can occur after a step's metrics and review packet
    are written but before the next five-step checkpoint.  Those observations
    are not part of the durable optimizer state and must not survive a replay.
    """

    if resume_step < 0:
        raise ValueError("resume_step must be non-negative")
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "logs/metrics.jsonl"
    retained_metrics: dict[int, dict[str, Any]] = {}
    discarded_metric_rows = 0
    duplicate_metric_rows = 0
    if metrics_path.is_file():
        for line_number, raw in enumerate(
            metrics_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
                step = int(row["rollout_step"])
            except Exception as exc:
                raise ValueError(
                    f"invalid metrics row {line_number}: {type(exc).__name__}: {exc}"
                ) from exc
            if step > resume_step:
                discarded_metric_rows += 1
                continue
            duplicate_metric_rows += int(step in retained_metrics)
            retained_metrics[step] = row
        _atomic_jsonl(
            metrics_path,
            [retained_metrics[step] for step in sorted(retained_metrics)],
        )

    removed: dict[str, list[str]] = {
        "trajectory_logs": [],
        "filtered_trajectory_logs": [],
        "dynamic_sampling_logs": [],
        "judge_audits": [],
        "candidate_workspaces": [],
        "incomplete_checkpoints": [],
    }
    file_targets = (
        (
            run_dir / "logs/trajectories",
            _TRAJECTORY_RE,
            "trajectory_logs",
        ),
        (
            run_dir / "logs/filtered_trajectories",
            _TRAJECTORY_RE,
            "filtered_trajectory_logs",
        ),
        (
            run_dir / "logs/dynamic_sampling",
            _DYNAMIC_RE,
            "dynamic_sampling_logs",
        ),
        (run_dir / "logs/judge_audits", _REVIEW_RE, "judge_audits"),
    )
    for root, pattern, label in file_targets:
        if not root.is_dir():
            continue
        for path in root.iterdir():
            step = _step_from_name(path, pattern)
            if step is not None and step > resume_step and path.is_file():
                path.unlink()
                removed[label].append(str(path.relative_to(run_dir)))

    workspace_root = run_dir / "candidate_workspaces"
    if workspace_root.is_dir():
        for path in workspace_root.iterdir():
            step = _step_from_name(path, _WORKSPACE_RE)
            if step is not None and step > resume_step and path.is_dir():
                shutil.rmtree(path)
                removed["candidate_workspaces"].append(
                    str(path.relative_to(run_dir))
                )

    checkpoint_root = run_dir / "checkpoints"
    if checkpoint_root.is_dir():
        for path in checkpoint_root.iterdir():
            step = _step_from_name(path, _CHECKPOINT_RE)
            if step is None or step <= resume_step or not path.is_dir():
                continue
            if (path / "_SUCCESS").is_file():
                raise RuntimeError(
                    f"complete checkpoint {path} is newer than resume step {resume_step}"
                )
            shutil.rmtree(path)
            removed["incomplete_checkpoints"].append(
                str(path.relative_to(run_dir))
            )

    report = {
        "resume_step": resume_step,
        "retained_metric_steps": sorted(retained_metrics),
        "discarded_metric_rows": discarded_metric_rows,
        "deduplicated_metric_rows": duplicate_metric_rows,
        "removed": removed,
    }
    reconciliation_log = run_dir / "logs/resume_reconciliation.jsonl"
    reconciliation_log.parent.mkdir(parents=True, exist_ok=True)
    with reconciliation_log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False) + "\n")
    return report
