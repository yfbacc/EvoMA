"""Durable, validated shot-level resume checkpoints.

The agentic-memory pipeline is sequential: shot ``n`` depends on the registry
snapshot and retriever plan produced after shot ``n - 1``.  A video file alone is
therefore not a safe resume marker.  This module records and validates the
complete contiguous prefix needed to resume without replaying earlier shots.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional


RESUME_VERSION = 1
MANIFEST_NAME = "shot_resume_manifest.json"
STORYBOARD_NAME = "shot_resume_storyboard.json"
REGISTRY_TYPES = ("character", "environment", "style", "noteworthy")
PLANNING_FIELDS = {
    "cam_idx",
    "env_idx",
    "visible_character_idxs",
    "noteworthy_idxs",
    "character_state_map",
    "env_state_map",
    "noteworthy_state_map",
}


@dataclass(frozen=True)
class ShotResumeState:
    completed_shot_idx: int
    next_shot_idx: int
    storyboard: list[dict[str, Any]]
    manifest: dict[str, Any]


class UnsafeShotRetryError(RuntimeError):
    """Raised when a retry would reuse state without a trusted checkpoint."""


def _json_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _storyboard_rows(storyboard: Iterable[Any]) -> list[dict[str, Any]]:
    rows = [_json_value(item) for item in storyboard]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Resume storyboard must contain JSON objects")
    return rows


def _source_storyboard_signature(storyboard: Iterable[Any]) -> str:
    rows = []
    for row in _storyboard_rows(storyboard):
        rows.append({key: value for key, value in row.items() if key not in PLANNING_FIELDS})
    blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _registry_has_post_initial_state(path: Path) -> bool:
    """Return whether a persisted registry contains state created after shot 0."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return True
    for entry in payload.get("entries") or []:
        for key in ("created_at_shot", "updated_at_shot"):
            value = entry.get(key)
            if isinstance(value, int) and value > 0:
                return True
        for state in entry.get("states") or []:
            for key in ("created_at_shot", "updated_at_shot"):
                value = state.get(key)
                if isinstance(value, int) and value > 0:
                    return True
        for record in entry.get("history") or []:
            value = record.get("shot_idx")
            if isinstance(value, int) and value > 0:
                return True
    return False


def unsafe_retry_reasons(
    working_dir: str | Path,
    *,
    resume_state: Optional[ShotResumeState],
) -> list[str]:
    """Describe stale state that cannot safely be replayed from shot zero."""

    if resume_state is not None:
        return []
    root = Path(working_dir)
    reasons: list[str] = []
    manifest_path = root / MANIFEST_NAME
    if manifest_path.exists():
        reasons.append("resume manifest is invalid or is legacy-bootstrapped")
    shots_dir = root / "shots"
    if shots_dir.is_dir() and any(path.is_file() for path in shots_dir.rglob("*")):
        reasons.append("shot attempt artifacts exist without a trusted resume manifest")
    registry_paths = [
        root / "agentic_memory" / "character_memory" / "registry.json",
        root / "agentic_memory" / "environment_memory" / "registry.json",
        root / "agentic_memory" / "style_memory" / "registry.json",
        root / "agentic_memory" / "noteworthy_memory" / "registry.json",
    ]
    if any(path.is_file() and _registry_has_post_initial_state(path) for path in registry_paths):
        reasons.append("memory registries contain post-initial shot state")
    return reasons


def require_safe_retry_state(
    working_dir: str | Path,
    *,
    resume_state: Optional[ShotResumeState],
) -> None:
    """Fail closed instead of replaying shot zero with future memory state."""

    reasons = unsafe_retry_reasons(working_dir, resume_state=resume_state)
    if not reasons:
        return
    raise UnsafeShotRetryError(
        "Unsafe retry blocked: "
        + "; ".join(reasons)
        + ". Rerun with --output-dir pointing to a new directory."
    )


def quarantine_incomplete_suffix(
    working_dir: str | Path,
    next_shot_idx: int,
) -> Optional[Path]:
    """Move non-checkpointed shot artifacts aside before a trusted resume.

    A failed shot may already have a description, first frame, or video. Those
    files must not be paired with a newly decomposed shot on retry. Moving them
    keeps the evidence recoverable while ensuring the resumed shot is rebuilt.
    """

    root = Path(working_dir)
    shots_dir = root / "shots"
    suffix_dirs = []
    if shots_dir.is_dir():
        for path in shots_dir.iterdir():
            if path.is_dir() and path.name.isdigit() and int(path.name) >= next_shot_idx:
                suffix_dirs.append(path)
    stale_final_paths = [
        path
        for path in (
            root / "final_video.mp4",
            root / "final_video_with_refs.mp4",
        )
        if path.exists()
    ]
    if not suffix_dirs and not stale_final_paths:
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    archive = root / "retry_archive" / f"resume_from_shot_{next_shot_idx}_{stamp}"
    archived = []
    for source in sorted(suffix_dirs, key=lambda path: int(path.name)):
        target = archive / "shots" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        archived.append(str(source.relative_to(root)))
    for source in stale_final_paths:
        target = archive / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        archived.append(str(source.relative_to(root)))
    _write_json_atomic(
        archive / "archive_manifest.json",
        {
            "reason": "non-checkpointed retry suffix",
            "next_shot_idx": next_shot_idx,
            "archived_paths": archived,
        },
    )
    return archive


def _required_shot_paths(root: Path, shot_idx: int) -> dict[str, Path]:
    shot = root / "shots" / str(shot_idx)
    memory = shot / "memory"
    paths = {
        "shot_description": shot / "shot_description.json",
        "first_frame": shot / "first_frame.png",
        "video": shot / "video.mp4",
        "memory_complete": memory / "memory_complete.json",
    }
    paths.update(
        {
            f"{kind}_registry": memory / "registry_snapshot" / f"{kind}_registry.json"
            for kind in REGISTRY_TYPES
        }
    )
    return paths


def inspect_completed_shot(
    working_dir: str | Path,
    shot_idx: int,
    *,
    video_validator: Optional[Callable[[str], Any]] = None,
) -> Optional[dict[str, Any]]:
    """Return a hash-anchored checkpoint entry, or ``None`` if incomplete."""

    root = Path(working_dir)
    paths = _required_shot_paths(root, shot_idx)
    if any(not path.is_file() or path.stat().st_size <= 0 for path in paths.values()):
        return None
    try:
        description = json.loads(paths["shot_description"].read_text(encoding="utf-8"))
        complete = json.loads(paths["memory_complete"].read_text(encoding="utf-8"))
        if int(description.get("idx")) != shot_idx:
            return None
        if int(complete.get("shot_idx")) != shot_idx:
            return None
        for kind in REGISTRY_TYPES:
            payload = json.loads(paths[f"{kind}_registry"].read_text(encoding="utf-8"))
            if not isinstance(payload.get("entries"), list):
                return None
        if video_validator is not None:
            video_validator(str(paths["video"]))
    except Exception:
        return None
    return {
        "shot_idx": shot_idx,
        "artifacts": {
            name: {
                "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
            for name, path in paths.items()
        },
    }


def discover_completed_prefix(
    working_dir: str | Path,
    total_shots: int,
    *,
    video_validator: Optional[Callable[[str], Any]] = None,
) -> list[dict[str, Any]]:
    """Discover the longest safe, contiguous prefix starting at shot zero."""

    completed = []
    for shot_idx in range(total_shots):
        entry = inspect_completed_shot(
            working_dir,
            shot_idx,
            video_validator=video_validator,
        )
        if entry is None:
            break
        completed.append(entry)
    return completed


def write_resume_checkpoint(
    working_dir: str | Path,
    storyboard: Iterable[Any],
    completed_shot_idx: int,
    *,
    video_validator: Optional[Callable[[str], Any]] = None,
    bootstrapped: bool = False,
) -> Optional[ShotResumeState]:
    """Atomically record a complete prefix and its runtime storyboard."""

    root = Path(working_dir)
    rows = _storyboard_rows(storyboard)
    if completed_shot_idx < 0 or completed_shot_idx >= len(rows):
        return None
    completed = discover_completed_prefix(
        root,
        len(rows),
        video_validator=video_validator,
    )
    if len(completed) <= completed_shot_idx:
        return None
    completed = completed[: completed_shot_idx + 1]
    storyboard_path = root / STORYBOARD_NAME
    _write_json_atomic(storyboard_path, rows)
    previous_manifest = {}
    manifest_path = root / MANIFEST_NAME
    if manifest_path.is_file():
        try:
            previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            previous_manifest = {}
    resume_history = list(previous_manifest.get("resume_history") or [])
    if bootstrapped:
        resume_event = {
            "type": "legacy_prefix_bootstrap",
            "completed_shot_idx": completed_shot_idx,
            "next_shot_idx": completed_shot_idx + 1,
        }
        if resume_event not in resume_history:
            resume_history.append(resume_event)
    manifest = {
        "version": RESUME_VERSION,
        "status": "ready",
        "completed_shot_idx": completed_shot_idx,
        "next_shot_idx": completed_shot_idx + 1,
        "total_shots": len(rows),
        "source_storyboard_signature": _source_storyboard_signature(rows),
        "storyboard": {
            "path": STORYBOARD_NAME,
            "sha256": _file_sha256(storyboard_path),
        },
        "completed_shots": completed,
        "bootstrapped_from_legacy_artifacts": bool(
            bootstrapped
            or previous_manifest.get("bootstrapped_from_legacy_artifacts", False)
        ),
        "initial_completed_shot_idx": previous_manifest.get(
            "initial_completed_shot_idx",
            completed_shot_idx,
        ),
        "resume_history": resume_history,
    }
    _write_json_atomic(manifest_path, manifest)
    return ShotResumeState(
        completed_shot_idx=completed_shot_idx,
        next_shot_idx=completed_shot_idx + 1,
        storyboard=rows,
        manifest=manifest,
    )


def load_resume_checkpoint(
    working_dir: str | Path,
    expected_storyboard: Iterable[Any],
    *,
    video_validator: Optional[Callable[[str], Any]] = None,
    allow_legacy_bootstrap: bool = False,
) -> Optional[ShotResumeState]:
    """Load a checkpoint only when storyboard and every prefix artifact match."""

    root = Path(working_dir)
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != RESUME_VERSION:
            return None
        if (
            manifest.get("bootstrapped_from_legacy_artifacts", False)
            and not allow_legacy_bootstrap
        ):
            return None
        if manifest.get("source_storyboard_signature") != _source_storyboard_signature(
            expected_storyboard
        ):
            return None
        completed_idx = int(manifest["completed_shot_idx"])
        next_idx = int(manifest["next_shot_idx"])
        if next_idx != completed_idx + 1:
            return None
        storyboard_path = root / manifest["storyboard"]["path"]
        if _file_sha256(storyboard_path) != manifest["storyboard"]["sha256"]:
            return None
        rows = json.loads(storyboard_path.read_text(encoding="utf-8"))
        if len(rows) != int(manifest["total_shots"]):
            return None
        if _source_storyboard_signature(rows) != manifest["source_storyboard_signature"]:
            return None
        entries = manifest.get("completed_shots") or []
        if [entry.get("shot_idx") for entry in entries] != list(range(completed_idx + 1)):
            return None
        for entry in entries:
            fresh = inspect_completed_shot(
                root,
                int(entry["shot_idx"]),
                video_validator=video_validator,
            )
            if fresh != entry:
                return None
    except Exception:
        return None
    return ShotResumeState(
        completed_shot_idx=completed_idx,
        next_shot_idx=next_idx,
        storyboard=rows,
        manifest=manifest,
    )


def prepare_resume_checkpoint(
    working_dir: str | Path,
    current_storyboard: Iterable[Any],
    expected_storyboard: Iterable[Any],
    *,
    video_validator: Optional[Callable[[str], Any]] = None,
    allow_legacy_bootstrap: bool = False,
) -> Optional[ShotResumeState]:
    """Load a runtime checkpoint; legacy bootstrap requires explicit opt-in."""

    state = load_resume_checkpoint(
        working_dir,
        expected_storyboard,
        video_validator=video_validator,
        allow_legacy_bootstrap=allow_legacy_bootstrap,
    )
    if state is not None:
        return state
    if not allow_legacy_bootstrap:
        return None
    rows = _storyboard_rows(current_storyboard)
    if _source_storyboard_signature(rows) != _source_storyboard_signature(expected_storyboard):
        return None
    completed = discover_completed_prefix(
        working_dir,
        len(rows),
        video_validator=video_validator,
    )
    if not completed:
        return None
    return write_resume_checkpoint(
        working_dir,
        rows,
        completed[-1]["shot_idx"],
        video_validator=video_validator,
        bootstrapped=True,
    )
