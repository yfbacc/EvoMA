"""Agentic Memory — IO-only handlers.

All decision-making is done in writer / verifier VLM calls (see
``controller.py``). This module just applies the finalized
``final_action`` dicts to the on-disk registries and state lists.

One public entry point:
    await manager._apply_action(final_action, source_frame_paths, shot_idx)

``final_action`` schema (see verifier prompt in controller.py):
    {
        "action_type": "ADD" | "UPDATE" | "DELETE" | "NONE",
        "memory_type": "character" | "environment" | "noteworthy" | "style",
        "target_id": "<existing entry_id or None>",
        "target_name": "<name, for brand-new ADD>",
        "target_state_idx": <int or None>,
        "proposed_text": "<new text>",
        "source_frame_for_state": "<optional selected source frame>",
    }
"""

from __future__ import annotations

import logging
import os
import shutil
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from PIL import Image

from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    CharacterStateInfo,
    EnvironmentMemoryEntry,
    EnvironmentStateInfo,
    MemoryHistoryRecord,
    NoteworthyMemoryEntry,
    NoteworthyStateInfo,
)
from interfaces.noteworthy import NoteworthyInScene

from utils.image import create_mosaic_image

from .utils import find_entry, sanitize_filename
from .state_feature_schema import normalize_character_state_features

logger = logging.getLogger(__name__)


def _next_available_memory_index(entries: List[object], attr: str) -> int:
    """Allocate after the largest existing non-negative planning index."""
    indices: List[int] = []
    for entry in entries or []:
        try:
            idx = int(getattr(entry, attr, -1))
        except (TypeError, ValueError):
            continue
        if idx >= 0:
            indices.append(idx)
    return max(indices, default=-1) + 1


def _frame_time_key(path: str) -> Tuple[int, int]:
    """Return ``(second, frame)`` parsed from names like ``sec03_f2.png``."""
    name = os.path.basename(path or "")
    sec = -1
    frame = -1
    if name.startswith("sec"):
        digits: List[str] = []
        for ch in name[3:]:
            if not ch.isdigit():
                break
            digits.append(ch)
        if digits:
            sec = int("".join(digits))
    marker = "_f"
    if marker in name:
        suffix = name.split(marker, 1)[1]
        digits = []
        for ch in suffix:
            if not ch.isdigit():
                break
            digits.append(ch)
        if digits:
            frame = int("".join(digits))
    return sec, frame


def _pick_source_frame(frame_paths: List[str]) -> Optional[str]:
    """Pick the latest valid source frame as a conservative fallback."""
    existing = [p for p in frame_paths or [] if _existing(p)]
    if not existing:
        return None
    indexed = list(enumerate(existing))
    indexed.sort(key=lambda item: (_frame_time_key(item[1]), item[0]))
    return indexed[-1][1]


def _resolve_source_frame(
    action: Dict, frame_paths: List[str],
) -> Optional[str]:
    """Prefer ``final_action.source_frame_for_state`` when set + reachable.

    Falls back to the latest valid frame in ``frame_paths``.
    """
    sel = (action or {}).get("source_frame_for_state")
    if sel:
        if os.path.exists(sel):
            return sel
        # Allow basename match within the provided list.
        base = os.path.basename(sel)
        for p in frame_paths or []:
            if os.path.basename(p) == base:
                return p
    return _pick_source_frame(frame_paths)


def _existing(path: Optional[str]) -> Optional[str]:
    return path if path and os.path.exists(path) else None


def _action_attached_character(action: Dict) -> Optional[str]:
    for key in ("attached_character", "associated_character"):
        value = (action or {}).get(key)
        if value:
            return str(value)
    features = (action or {}).get("proposed_state_features")
    if isinstance(features, dict):
        for key in ("attached_character", "associated_character", "owner_character"):
            value = features.get(key)
            if value:
                return str(value)
    return None


def _action_associated_environment(action: Dict) -> Optional[str]:
    for key in ("associated_environment", "attached_environment", "environment", "environment_identifier"):
        value = (action or {}).get(key)
        if value:
            return str(value)
    features = (action or {}).get("proposed_state_features")
    if isinstance(features, dict):
        for key in ("associated_environment", "attached_environment", "environment_identifier"):
            value = features.get(key)
            if value:
                return str(value)
    return None


def _action_scope_class(action: Dict) -> Optional[str]:
    value = (action or {}).get("scope_class")
    if value:
        return str(value)
    features = (action or {}).get("proposed_state_features")
    if isinstance(features, dict) and features.get("scope_class"):
        return str(features.get("scope_class"))
    return None


def _action_is_worn(action: Dict) -> bool:
    value = (action or {}).get("is_worn")
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "yes", "1"):
        return True
    features = (action or {}).get("proposed_state_features")
    if isinstance(features, dict):
        value = features.get("is_worn")
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "yes", "1"):
            return True
    return False


def _action_mirrors_character_state_idx(action: Dict) -> Optional[int]:
    raw = (action or {}).get("mirrors_character_state_idx")
    if raw is None:
        features = (action or {}).get("proposed_state_features")
        if isinstance(features, dict):
            raw = features.get("mirrors_character_state_idx")
    if raw is None or raw == "":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _add_boundary_history_metadata(
    payload: Dict,
    *,
    enabled: bool,
    attached_character: Optional[str],
    is_worn: bool,
    mirrors_character_state_idx: Optional[int],
    associated_environment: Optional[str],
    scope_class: Optional[str],
) -> Dict:
    if enabled:
        payload.update({
            "attached_character": attached_character,
            "is_worn": is_worn,
            "mirrors_character_state_idx": mirrors_character_state_idx,
            "associated_environment": associated_environment,
            "scope_class": scope_class,
        })
    return payload


def _parse_required_target_state_idx(
    action: Dict,
    summary: Dict,
    *,
    memory_type: str,
    target_id: Optional[str],
) -> Optional[int]:
    raw = (action or {}).get("target_state_idx")
    if raw is None:
        summary["note"] = f"UPDATE: {memory_type} {target_id} requires target_state_idx"
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        summary["note"] = f"UPDATE: invalid {memory_type} target_state_idx {raw!r} on {target_id}"
        return None


def _select_evidence_frames(action: Dict, frame_paths: List[str]) -> List[str]:
    """Return up to 4 source frames for state evidence.

    ``source_frame_for_state`` anchors the mosaic. Up to three additional,
    de-duplicated source frames provide context.
    """
    chosen = _resolve_source_frame(action, frame_paths)
    selected: List[str] = []
    if _existing(chosen):
        selected.append(chosen)  # type: ignore[arg-type]

    # Pick one representative frame per second first, so the evidence mosaic
    # captures the state transition instead of four near-duplicates. Within
    # each second, keep the later frame because it is closer to the clip's
    # completed state.
    per_second: Dict[int, str] = {}
    overflow: List[str] = []
    for p in frame_paths or []:
        if not _existing(p) or p in selected:
            continue
        sec, frame = _frame_time_key(p)
        if sec < 0:
            overflow.append(p)
        elif sec not in per_second:
            per_second[sec] = p
        else:
            _, old_frame = _frame_time_key(per_second[sec])
            if frame > old_frame:
                per_second[sec] = p

    # Prefer later seconds as references because they usually show the
    # completed state. The final mosaic is sorted chronologically below.
    candidates = [per_second[s] for s in sorted(per_second, reverse=True)]
    overflow_sorted = sorted(
        enumerate(overflow),
        key=lambda item: (_frame_time_key(item[1]), item[0]),
        reverse=True,
    )
    candidates.extend(p for _, p in overflow_sorted)

    for p in candidates:
        if len(selected) >= 4:
            break
        if p in selected:
            continue
        selected.append(p)
    selected_with_order = list(enumerate(selected))
    selected_with_order.sort(key=lambda item: (_frame_time_key(item[1]), item[0]))
    return [p for _, p in selected_with_order]


def _build_evidence_mosaic(
    *,
    action: Dict,
    source_frame_paths: List[str],
    output_dir: str,
) -> Optional[str]:
    """Create one 1-4 image evidence mosaic for state generation."""
    frames = _select_evidence_frames(action, source_frame_paths)
    if not frames:
        return None
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "evidence_mosaic.png")
    create_mosaic_image(
        frames,
        out_path,
        header_label="State Evidence - chronological",
    )
    return out_path


def _copy_primary_evidence(
    *,
    action: Dict,
    source_frame_paths: List[str],
    output_dir: str,
) -> Optional[str]:
    """Persist the verifier-selected target-state frame at its native size.

    The source frames normally live in a temporary sampling directory.  A
    stable copy next to the generated state asset both survives cleanup and
    lets image generation consume the authoritative evidence directly instead
    of only seeing a downscaled mosaic.
    """
    source = _resolve_source_frame(action, source_frame_paths)
    if not _existing(source):
        return None
    os.makedirs(output_dir, exist_ok=True)
    suffix = os.path.splitext(source)[1].lower() or ".png"
    out_path = os.path.join(output_dir, f"evidence_primary{suffix}")
    if os.path.abspath(source) != os.path.abspath(out_path):
        shutil.copy2(source, out_path)
    return out_path


def _normalized_evidence_region(action: Dict) -> Optional[Tuple[float, float, float, float]]:
    """Read an optional normalized target-state region from a final action.

    Accepted forms are ``[x_min, y_min, x_max, y_max]`` or an object with
    those four keys.  Invalid or degenerate regions fail open to the full
    primary frame; they must never prevent a valid memory update.
    """
    raw = (action or {}).get("source_region_for_state")
    values = None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        values = list(raw)
    elif isinstance(raw, dict):
        values = [
            raw.get("x_min"), raw.get("y_min"),
            raw.get("x_max"), raw.get("y_max"),
        ]
    if values is None:
        return None
    try:
        x_min, y_min, x_max, y_max = (float(value) for value in values)
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= value <= 1.0 for value in (x_min, y_min, x_max, y_max)):
        return None
    if x_max - x_min < 0.02 or y_max - y_min < 0.02:
        return None
    if x_max - x_min >= 0.98 and y_max - y_min >= 0.98:
        return None
    return x_min, y_min, x_max, y_max


def _build_evidence_region(
    *,
    action: Dict,
    primary_evidence_path: Optional[str],
    output_dir: str,
) -> Optional[str]:
    """Crop the verifier-selected changed region without rescaling it."""
    region = _normalized_evidence_region(action)
    if region is None or not _existing(primary_evidence_path):
        return None
    try:
        with Image.open(primary_evidence_path) as image:
            image.load()
            x_min, y_min, x_max, y_max = region
            box = (
                max(0, int(round(x_min * image.width))),
                max(0, int(round(y_min * image.height))),
                min(image.width, int(round(x_max * image.width))),
                min(image.height, int(round(y_max * image.height))),
            )
            if box[2] - box[0] < 16 or box[3] - box[1] < 16:
                return None
            out_path = os.path.join(output_dir, "evidence_region.png")
            image.crop(box).save(out_path)
            return out_path
    except Exception as exc:
        logger.warning("Failed to create target-state evidence crop: %s", exc)
        return None


def _state_generation_refs(
    *,
    base_ref_path: Optional[str],
    action: Dict,
    source_frame_paths: List[str],
    output_dir: str,
) -> List[str]:
    """Build evidence-first references for visual-state generation.

    Budget:
      1. base_ref: previous state image, when available
      2. evidence_primary: verifier-selected completed-state frame at native size
      3. evidence_region: optional native-detail crop of the changed region

    A chronological mosaic is still written beside the state asset for audit,
    but is intentionally not sent to the image generator.  It is useful for
    verifying a transition and harmful as the only high-detail state anchor.
    """
    refs: List[str] = []
    base = _existing(base_ref_path)
    if base:
        refs.append(base)
    primary = _copy_primary_evidence(
        action=action,
        source_frame_paths=source_frame_paths,
        output_dir=output_dir,
    )
    if primary:
        refs.append(primary)
    region = _build_evidence_region(
        action=action,
        primary_evidence_path=primary,
        output_dir=output_dir,
    )
    if region:
        refs.append(region)
    # Audit-only transition context.  Do not add this path to ``refs``.
    _build_evidence_mosaic(
        action=action,
        source_frame_paths=source_frame_paths,
        output_dir=output_dir,
    )
    return refs


def _state_generation_ref_parts(
    *,
    base_ref_path: Optional[str],
    refs: List[str],
) -> Tuple[Optional[str], Optional[List[str]]]:
    """Split previous-state reference from chronological source evidence."""
    base = _existing(base_ref_path)
    if base:
        evidence = [p for p in refs if p != base]
        return base, evidence or None
    return None, refs or None


class HandlerMixin:
    """IO-only handlers for final_actions. Mixed into AgenticMemoryManager."""

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------

    async def _apply_action(
        self,
        final_action: Dict,
        source_frame_paths: List[str],
        shot_idx: int,
        style: str,
    ) -> Dict:
        """Apply one final action. Returns a summary dict for logging."""
        atype = str(
            (final_action or {}).get("action_type", "NONE")
        ).upper()
        mtype = (final_action or {}).get("memory_type", "")
        summary = {
            "action_type": atype,
            "memory_type": mtype,
            "target_id": final_action.get("target_id"),
            "target_name": final_action.get("target_name"),
            "target_state_idx": final_action.get("target_state_idx"),
            "ok": False,
            "note": "",
        }
        if atype == "NONE":
            summary["ok"] = True
            summary["note"] = "no-op"
            return summary

        # Final hard stop for exact duplicate states. The controller performs
        # the same check on raw writer candidates for attribution/statistics;
        # this second tier also catches a verifier MODIFY that turns a novel
        # proposal into text already stored on the same memory entry.
        if atype in {"ADD", "UPDATE"}:
            duplicate = self._find_exact_state_description_duplicate(
                memory_type=mtype,
                target_id=final_action.get("target_id"),
                target_name=final_action.get("target_name"),
                state_description=final_action.get("proposed_text"),
                state_features=final_action.get("proposed_state_features"),
            )
            if duplicate is not None:
                summary["duplicate_state"] = True
                summary["duplicate_match"] = duplicate
                summary["note"] = (
                    "exact duplicate state_description blocked before registry write"
                )
                return summary

        try:
            if atype == "DELETE":
                self._apply_delete(final_action, shot_idx, summary)
            elif mtype == "noteworthy":
                await self._apply_noteworthy(final_action, source_frame_paths, shot_idx, style, summary)
            elif mtype == "character":
                await self._apply_character(final_action, source_frame_paths, shot_idx, style, summary)
            elif mtype == "environment":
                await self._apply_environment(final_action, source_frame_paths, shot_idx, style, summary)
            elif mtype == "style":
                self._apply_style(final_action, source_frame_paths, shot_idx, summary)
            else:
                summary["note"] = f"unknown memory_type: {mtype}"
        except Exception as e:
            logger.exception("apply failed: %s", e)
            summary["note"] = f"error: {type(e).__name__}: {e}"
        return summary

    # ------------------------------------------------------------------
    # DELETE (same for all memory_type)
    # ------------------------------------------------------------------

    def _apply_delete(self, action: Dict, shot_idx: int, summary: Dict) -> None:
        mtype = action.get("memory_type")
        tid = action.get("target_id")
        stores = {
            "character": self.character_memory,
            "environment": self.environment_memory,
            "style": self.style_memory,
            "noteworthy": self.noteworthy_memory,
        }
        store = stores.get(mtype)
        if store is None:
            summary["note"] = f"DELETE: bad memory_type {mtype}"
            return
        entry = find_entry(tid, store)
        if entry is None:
            summary["note"] = f"DELETE target not found: {tid}"
            return
        entry.status = "archived"
        entry.updated_at_shot = shot_idx
        entry.history.append(MemoryHistoryRecord(
            timestamp=datetime.now().isoformat(),
            shot_idx=shot_idx,
            event="DELETE",
            prev_value=None,
            new_value=None,
            reasoning=str(action.get("reason", "") or action.get("reasoning", "")),
            source_frames=[],
        ))
        summary["ok"] = True
        summary["note"] = f"archived {tid}"

    # ------------------------------------------------------------------
    # Noteworthy (multi-state)
    # ------------------------------------------------------------------

    async def _apply_noteworthy(
        self,
        action: Dict,
        source_frame_paths: List[str],
        shot_idx: int,
        style: str,
        summary: Dict,
    ) -> None:
        atype = action["action_type"]
        tid = action.get("target_id")
        src_frame = _resolve_source_frame(action, source_frame_paths)

        # ADD creates a new entity; UPDATE appends a new state. Both need
        # visual evidence because noteworthy memory is now a first-class
        # visual bank with clean object reference images.
        needs_src = atype in ("ADD", "UPDATE")
        if needs_src and (src_frame is None or not os.path.exists(src_frame)):
            summary["ok"] = False
            summary["note"] = (
                f"skipped noteworthy {atype}: no source frame available "
                "(visual memory actions require source-frame evidence)"
            )
            return

        async def _generate_noteworthy_ref(
            *,
            entry_name: str,
            category: str,
            static_features: str,
            state_description: str,
            narrative_significance: str,
            state_idx: int,
            version: int,
            state_features: Optional[Dict] = None,
            base_ref_path: Optional[str] = None,
        ) -> Optional[str]:
            safe = sanitize_filename(entry_name)
            version_dir = os.path.join(
                self.noteworthy_dir, safe, f"state_{state_idx}", f"version_{version}",
            )
            os.makedirs(version_dir, exist_ok=True)
            out_path = os.path.join(version_dir, "noteworthy.png")
            generator = getattr(self, "noteworthy_image_generator", None)
            if generator is None:
                if src_frame and os.path.exists(src_frame):
                    shutil.copy2(src_frame, out_path)
                    return out_path
                return None
            refs = _state_generation_refs(
                base_ref_path=base_ref_path,
                action=action,
                source_frame_paths=source_frame_paths,
                output_dir=version_dir,
            )
            item = NoteworthyInScene(
                idx=0,
                identifier_in_scene=entry_name,
                category=category or "prop",
                static_features=static_features,
                state_description=state_description,
                state_features=state_features or {},
                narrative_significance=narrative_significance,
            )
            ref_image, evidence_refs = _state_generation_ref_parts(
                base_ref_path=base_ref_path,
                refs=refs,
            )
            img = await generator.generate_noteworthy_image(
                noteworthy=item,
                style=style,
                reference_image_path=ref_image,
                source_frame_paths=evidence_refs,
                visual_state_spec=(
                    action.get("visual_state_spec")
                    if isinstance(action.get("visual_state_spec"), dict)
                    else None
                ),
            )
            img.save(out_path)
            return out_path

        # ADD — brand-new entity only.
        if atype == "ADD" and tid is None:
            boundary_controls = bool(getattr(self, "enable_noteworthy_boundary_controls", False))
            text = str(action.get("proposed_text", "") or "")
            raw_name = action.get("target_name") or (text[:60] if text else f"Item_{shot_idx}")
            concise_name = await self._generate_concise_name(raw_name)
            safe = sanitize_filename(concise_name)
            entry_id = f"noteworthy_{safe}"
            category = str(action.get("category", "") or "prop")
            static_features = str(action.get("static_features", "") or text)
            narrative_significance = str(action.get("narrative_significance", "") or "")
            attached_character = _action_attached_character(action) if boundary_controls else None
            is_worn = _action_is_worn(action) if boundary_controls else False
            mirrors_character_state_idx = (
                _action_mirrors_character_state_idx(action)
                if boundary_controls else None
            )
            associated_environment = _action_associated_environment(action) if boundary_controls else None
            scope_class = _action_scope_class(action) if boundary_controls else None
            img_path = await _generate_noteworthy_ref(
                entry_name=concise_name,
                category=category,
                static_features=static_features,
                state_description=text,
                state_features={},
                narrative_significance=narrative_significance,
                state_idx=0,
                version=0,
            )
            if not _existing(img_path):
                summary["ok"] = False
                summary["note"] = f"skipped noteworthy ADD: failed to generate state_0 image"
                return
            st = NoteworthyStateInfo(
                state_idx=0, state_label=(text[:80] if text else ""),
                state_description=text,
                original_state_description=text,
                state_features={},
                attached_character=attached_character,
                is_worn=is_worn,
                mirrors_character_state_idx=mirrors_character_state_idx,
                associated_environment=associated_environment,
                scope_class=scope_class,
                image_path=img_path,
                version=0, created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            st.original_state_features = dict(st.state_features)
            entry = NoteworthyMemoryEntry(
                entry_id=entry_id, name=concise_name, version=0, status="active",
                noteworthy_idx=_next_available_memory_index(
                    self.noteworthy_memory,
                    "noteworthy_idx",
                ),
                identifier=concise_name,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
                description=static_features, category=category,
                associated_character=attached_character,
                associated_environment=associated_environment,
                states=[st],
                active_state_idx=0,
                image_path=img_path, state_description=text,
                narrative_significance=narrative_significance, reasoning="",
                history=[MemoryHistoryRecord(
                    timestamp=datetime.now().isoformat(),
                    shot_idx=shot_idx, event="ADD", prev_value=None,
                    new_value=_add_boundary_history_metadata(
                        {
                            "state_idx": 0,
                            "state_description": text,
                            "state_features": st.state_features,
                            "image_path": img_path,
                        },
                        enabled=boundary_controls,
                        attached_character=attached_character,
                        is_worn=is_worn,
                        mirrors_character_state_idx=mirrors_character_state_idx,
                        associated_environment=associated_environment,
                        scope_class=scope_class,
                    ),
                    reasoning=str(action.get("reason", "")),
                    source_frames=[src_frame] if src_frame else [],
                )],
            )
            self.noteworthy_memory.append(entry)
            summary["ok"] = True
            summary["target_id"] = entry_id
            summary["target_state_idx"] = 0
            summary["note"] = f"ADD new noteworthy entity {entry_id} state_0"
            return

        if atype == "ADD" and tid is not None:
            summary["note"] = (
                "ADD with target_id is invalid; existing entries must use UPDATE"
            )
            return

        # UPDATE — append a new state; never overwrite old states.
        if atype == "UPDATE":
            entry = find_entry(tid, self.noteworthy_memory)
            if entry is None:
                summary["note"] = f"UPDATE target not found: {tid}"
                return
            boundary_controls = bool(getattr(self, "enable_noteworthy_boundary_controls", False))
            if not (entry.states or []):
                placeholder_only = (
                    bool(getattr(entry, "planned_future_only", False))
                    or not bool(getattr(entry, "initial_state_is_available", True))
                )
                if not placeholder_only:
                    summary["note"] = (
                        f"UPDATE: noteworthy {tid} has no base states and "
                        "is not a planned future placeholder"
                    )
                    return
                new_idx = 0
                new_text = str(action.get("proposed_text") or action.get("target_name") or entry.name)
                attached_character = (
                    _action_attached_character(action) or entry.associated_character
                    if boundary_controls else None
                )
                is_worn = _action_is_worn(action) if boundary_controls else False
                mirrors_character_state_idx = (
                    _action_mirrors_character_state_idx(action)
                    if boundary_controls else None
                )
                associated_environment = (
                    _action_associated_environment(action) or entry.associated_environment
                    if boundary_controls else None
                )
                scope_class = _action_scope_class(action) if boundary_controls else None
                img_path = await _generate_noteworthy_ref(
                    entry_name=entry.name,
                    category=entry.category,
                    static_features=entry.description,
                    state_description=new_text,
                    state_features={},
                    narrative_significance=entry.narrative_significance,
                    state_idx=new_idx,
                    version=0,
                    base_ref_path=None,
                )
                if not _existing(img_path):
                    summary["ok"] = False
                    summary["note"] = "skipped noteworthy placeholder materialize: failed to generate state_0 image"
                    return
                st = NoteworthyStateInfo(
                    state_idx=new_idx,
                    state_label=action.get("state_label", "") or "Initial observed state",
                    state_description=new_text,
                    original_state_description=new_text,
                    state_features={},
                    attached_character=attached_character,
                    is_worn=is_worn,
                    mirrors_character_state_idx=mirrors_character_state_idx,
                    associated_environment=associated_environment,
                    scope_class=scope_class,
                    image_path=img_path,
                    version=0,
                    created_at_shot=shot_idx,
                    updated_at_shot=shot_idx,
                )
                st.original_state_features = dict(st.state_features)
                entry.states.append(st)
                entry.active_state_idx = 0
                entry.updated_at_shot = shot_idx
                entry.state_description = st.state_description
                entry.image_path = st.image_path
                entry.initial_state_is_available = True
                entry.planned_future_only = False
                if boundary_controls and attached_character and not entry.associated_character:
                    entry.associated_character = attached_character
                if boundary_controls and associated_environment and not entry.associated_environment:
                    entry.associated_environment = associated_environment
                entry.history.append(MemoryHistoryRecord(
                    timestamp=datetime.now().isoformat(),
                    shot_idx=shot_idx,
                    event="ADD",
                    prev_value={
                        "planned_future_only": True,
                        "first_appearance_shot": getattr(entry, "first_appearance_shot", None),
                        "planning_note": getattr(entry, "planning_note", ""),
                    },
                    new_value=_add_boundary_history_metadata(
                        {
                            "state_idx": 0,
                            "state_description": st.state_description,
                            "state_features": st.state_features,
                            "image_path": st.image_path,
                            "version": 0,
                        },
                        enabled=boundary_controls,
                        attached_character=attached_character,
                        is_worn=is_worn,
                        mirrors_character_state_idx=mirrors_character_state_idx,
                        associated_environment=associated_environment,
                        scope_class=scope_class,
                    ),
                    reasoning=str(action.get("reason", "")),
                    source_frames=[src_frame] if src_frame else [],
                ))
                summary["ok"] = True
                summary["target_state_idx"] = 0
                summary["note"] = f"materialized noteworthy placeholder {tid} state_0"
                return

            parsed_base_idx = _parse_required_target_state_idx(
                action, summary, memory_type="noteworthy", target_id=tid,
            )
            if parsed_base_idx is None:
                return
            base_idx = parsed_base_idx
            base = next((s for s in entry.states if s.state_idx == base_idx), None)
            if base is None:
                summary["note"] = f"UPDATE: base state_idx {base_idx} not found on {tid}"
                return
            new_idx = (max((s.state_idx for s in entry.states), default=-1)) + 1
            new_text = str(action.get("proposed_text", base.state_description))
            attached_character = (
                _action_attached_character(action) or entry.associated_character
                if boundary_controls else None
            )
            is_worn = _action_is_worn(action) if boundary_controls else False
            mirrors_character_state_idx = (
                _action_mirrors_character_state_idx(action)
                if boundary_controls else None
            )
            associated_environment = (
                _action_associated_environment(action) or entry.associated_environment
                if boundary_controls else None
            )
            scope_class = _action_scope_class(action) if boundary_controls else None
            img_path = await _generate_noteworthy_ref(
                entry_name=entry.name,
                category=entry.category,
                static_features=entry.description,
                state_description=new_text,
                state_features={},
                narrative_significance=entry.narrative_significance,
                state_idx=new_idx,
                version=0,
                base_ref_path=base.image_path,
            )
            if not _existing(img_path):
                summary["ok"] = False
                summary["note"] = (
                    f"skipped noteworthy UPDATE: failed to generate "
                    f"state_{new_idx} image"
                )
                return
            st = NoteworthyStateInfo(
                state_idx=new_idx,
                state_label=action.get("state_label", "") or "",
                state_description=new_text,
                original_state_description=new_text,
                state_features={},
                attached_character=attached_character,
                is_worn=is_worn,
                mirrors_character_state_idx=mirrors_character_state_idx,
                associated_environment=associated_environment,
                scope_class=scope_class,
                image_path=img_path,
                version=0,
                created_at_shot=shot_idx,
                updated_at_shot=shot_idx,
            )
            st.original_state_features = dict(st.state_features)
            history_record = MemoryHistoryRecord(
                timestamp=datetime.now().isoformat(),
                shot_idx=shot_idx, event="UPDATE",
                prev_value={"base_state_idx": base_idx,
                            "state_description": base.state_description,
                            "image_path": base.image_path},
                new_value=_add_boundary_history_metadata(
                    {
                        "state_idx": new_idx,
                        "state_description": st.state_description,
                        "state_features": st.state_features,
                        "image_path": st.image_path,
                        "version": 0,
                    },
                    enabled=boundary_controls,
                    attached_character=attached_character,
                    is_worn=is_worn,
                    mirrors_character_state_idx=mirrors_character_state_idx,
                    associated_environment=associated_environment,
                    scope_class=scope_class,
                ),
                reasoning=str(action.get("reason", "")),
                source_frames=[src_frame] if src_frame else [],
            )
            entry.states.append(st)
            st.updated_at_shot = shot_idx
            entry.updated_at_shot = shot_idx
            if boundary_controls and attached_character and not entry.associated_character:
                entry.associated_character = attached_character
            if boundary_controls and associated_environment and not entry.associated_environment:
                entry.associated_environment = associated_environment
            if (
                boundary_controls
                and not is_worn
                and mirrors_character_state_idx is None
            ):
                entry.active_state_idx = new_idx
                entry.state_description = st.state_description
                entry.image_path = st.image_path
            # Worn mirror states remain controlled by the storyboard state map
            # so they cannot drift away from their mirrored character state.
            entry.history.append(history_record)
            summary["ok"] = True
            summary["target_state_idx"] = new_idx
            summary["note"] = f"UPDATE appended noteworthy {tid} state_{new_idx} from base state_{base_idx}"
            return

        summary["note"] = f"noteworthy {atype} not supported"

    # ------------------------------------------------------------------
    # Character
    # ------------------------------------------------------------------

    async def _apply_character(
        self,
        action: Dict,
        source_frame_paths: List[str],
        shot_idx: int,
        style: str,
        summary: Dict,
    ) -> None:
        atype = action["action_type"]
        tid = action.get("target_id")

        # Defence-in-depth: visual state generation always needs a source frame.
        src_resolved = _resolve_source_frame(action, source_frame_paths)
        needs_src = atype in ("ADD", "UPDATE")
        if needs_src and (src_resolved is None or not os.path.exists(src_resolved)):
            summary["ok"] = False
            summary["note"] = (
                f"skipped character {atype}: no source frame available "
                "(visual memory actions require source-frame evidence)"
            )
            return

        if atype == "ADD" and tid is not None:
            summary["note"] = (
                "ADD with target_id is invalid; existing entries must use UPDATE"
            )
            return

        # ---------- UPDATE appends a new character state ----------
        if atype == "UPDATE":
            entry = find_entry(tid, self.character_memory)
            if entry is None:
                summary["note"] = f"UPDATE target not found: {tid}"
                return
            parsed_base_idx = _parse_required_target_state_idx(
                action, summary, memory_type="character", target_id=tid,
            )
            if parsed_base_idx is None:
                return
            base_idx = parsed_base_idx
            base = next((s for s in entry.states if s.state_idx == base_idx), None)
            if base is None:
                summary["note"] = f"UPDATE: character base state_idx {base_idx} not found"
                return

        # ---------- UPDATE new state on existing character ----------
        if atype == "UPDATE" and tid is not None:
            entry = find_entry(tid, self.character_memory)
            if entry is None:
                summary["note"] = f"{atype} new-state target not found: {tid}"
                return
            new_idx = (max((s.state_idx for s in entry.states), default=-1)) + 1
            base_text = getattr(locals().get("base", None), "state_description", "")
            new_text = str(action.get("proposed_text") or base_text)
            st = CharacterStateInfo(
                state_idx=new_idx,
                state_label=action.get("state_label", "") or "",
                state_description=new_text,
                original_state_description=new_text,
                state_features=normalize_character_state_features(
                    action.get("proposed_state_features"),
                    full_dictionary_tracking=getattr(
                        self, "enable_full_dictionary_tracking", True,
                    ),
                ) if getattr(self, "enable_structured_state_features", False) else {},
                portrait_paths={},
                version=0,
                trigger_description=None,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            st.original_state_features = dict(st.state_features)
            changed_keys = list(action.get("changed_keys") or [])
            before_snapshot = dict(action.get("changed_state_features_before") or {})
            after_snapshot = dict(action.get("changed_state_features_after") or {})
            if changed_keys and not before_snapshot:
                base_features = getattr(base, "state_features", {}) or {}
                before_snapshot = {
                    key: base_features.get(key) for key in changed_keys
                }
            if changed_keys and not after_snapshot:
                after_snapshot = {
                    key: st.state_features.get(key) for key in changed_keys
                }
            st.changed_keys = changed_keys
            st.changed_state_features_before = before_snapshot
            st.changed_state_features_after = after_snapshot
            try:
                await self._generate_character_state_portraits(
                    entry=entry, state=st, new_text=new_text,
                    new_version=0, shot_idx=shot_idx, style=style,
                    source_frame_paths=source_frame_paths, action=action,
                )
            except Exception as e:
                logger.warning("Character ADD-state image generation failed: %s", e)
            if not st.portrait_paths:
                summary["ok"] = False
                summary["note"] = (
                    f"skipped character {atype}: failed to generate "
                    f"state_{new_idx} portrait assets"
                )
                return
            history_record = MemoryHistoryRecord(
                timestamp=datetime.now().isoformat(),
                shot_idx=shot_idx, event=atype,
                prev_value={"base_state_idx": base_idx}
                if atype == "UPDATE" else None,
                new_value={"state_idx": new_idx, "state_description": new_text,
                           "state_features": st.state_features,
                           "changed_keys": st.changed_keys,
                           "changed_state_features_before": st.changed_state_features_before,
                           "changed_state_features_after": st.changed_state_features_after},
                reasoning=str(action.get("reason", "")),
                source_frames=[src_resolved] if src_resolved else [],
            )
            entry.states.append(st)
            entry.updated_at_shot = shot_idx
            # NOTE: do NOT auto-advance entry.active_state_idx. Creating a
            # new state in memory does not by itself mean the entity is
            # currently in that state — the storyboard state_map decides.
            # manager._sync_active_state_idx_from_maps runs at end of shot.
            entry.history.append(history_record)
            summary["ok"] = True
            summary["note"] = f"{atype} appended state_{new_idx} on character {tid}"
            summary["target_state_idx"] = new_idx
            return

        # ---------- ADD brand-new character (target_id is None) ----------
        if atype == "ADD" and tid is None:
            text = str(action.get("proposed_text", "") or "")
            raw_name = action.get("target_name") or (text[:60] if text else f"Character_{shot_idx}")
            concise_name = await self._generate_concise_name(raw_name)
            safe = sanitize_filename(concise_name)
            entry_id = f"character_{safe}"
            # Build an empty CharacterMemoryEntry shell first (we need entry.identifier
            # etc. for portrait paths).
            static_features = str(action.get("static_features", "") or text)
            entry = CharacterMemoryEntry(
                entry_id=entry_id,
                character_idx=_next_available_memory_index(
                    self.character_memory,
                    "character_idx",
                ),
                identifier=safe,
                name=concise_name,
                version=0, status="active",
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
                static_features=static_features,
                state_description=text,
                portrait_paths={},
                active_state_idx=0,
                states=[],
                history=[],
            )
            # Generate full 3 views for state_0.
            st = CharacterStateInfo(
                state_idx=0, state_label="", state_description=text,
                original_state_description=text,
                state_features=normalize_character_state_features(
                    action.get("proposed_state_features"),
                    full_dictionary_tracking=getattr(
                        self, "enable_full_dictionary_tracking", True,
                    ),
                ) if getattr(self, "enable_structured_state_features", False) else {},
                portrait_paths={}, version=0,
                trigger_description=None,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            st.original_state_features = dict(st.state_features)
            try:
                await self._generate_character_state_portraits(
                    entry=entry, state=st, new_text=text,
                    new_version=0, shot_idx=shot_idx, style=style,
                    source_frame_paths=source_frame_paths, action=action,
                )
            except Exception as e:
                logger.warning("Character ADD brand-new image generation failed: %s", e)
            if not st.portrait_paths:
                summary["ok"] = False
                summary["note"] = "skipped character ADD: failed to generate state_0 portrait assets"
                return
            entry.states = [st]
            entry.portrait_paths = dict(st.portrait_paths)
            entry.history.append(MemoryHistoryRecord(
                timestamp=datetime.now().isoformat(),
                shot_idx=shot_idx, event="ADD",
                prev_value=None,
                new_value={"entry_id": entry_id, "state_idx": 0,
                           "state_description": text,
                           "state_features": st.state_features},
                reasoning=str(action.get("reason", "")),
                source_frames=[src_resolved] if src_resolved else [],
            ))
            self.character_memory.append(entry)
            summary["ok"] = True
            summary["target_id"] = entry_id
            summary["target_state_idx"] = 0
            summary["note"] = f"ADD new character entity {entry_id} state_0"
            return

        summary["note"] = f"character {atype} not supported"

    async def _generate_character_state_portraits(
        self,
        *,
        entry: CharacterMemoryEntry,
        state: CharacterStateInfo,
        new_text: str,
        new_version: int,
        shot_idx: int,
        style: str,
        source_frame_paths: List[str],
        action: Dict,
    ) -> None:
        """Generate front / side / back portraits for a character state."""
        from interfaces.character import CharacterInScene
        tmp_char = CharacterInScene(
            idx=entry.character_idx if entry.character_idx >= 0 else 0,
            identifier_in_scene=entry.identifier or entry.name,
            is_visible=True,
            static_features=entry.static_features,
            state_description=new_text,
            state_features=getattr(state, "state_features", {}) or {},
        )
        version_dir = os.path.join(
            self.char_dir, "portraits", entry.identifier or entry.name,
            f"state_{state.state_idx}", f"version_{new_version}",
        )
        os.makedirs(version_dir, exist_ok=True)
        base_idx = int(action.get("target_state_idx", entry.active_state_idx) or 0)
        base_state = next((s for s in entry.states if s.state_idx == base_idx), None)
        base_ref_path = None
        if base_state is not None:
            base_ref_path = (base_state.portrait_paths or {}).get("front")
        if not base_ref_path:
            base_ref_path = (entry.portrait_paths or {}).get("front")
        refs = _state_generation_refs(
            base_ref_path=base_ref_path,
            action=action,
            source_frame_paths=source_frame_paths,
            output_dir=version_dir,
        )
        ref_image, evidence_refs = _state_generation_ref_parts(
            base_ref_path=base_ref_path,
            refs=refs,
        )
        visual_state_spec = action.get("visual_state_spec")
        if not isinstance(visual_state_spec, dict):
            visual_state_spec = None

        if ref_image:
            front_img = await self.character_portraits_generator.generate_state_front_portrait(
                character=tmp_char,
                state=state,
                style=style,
                prev_state_front_image_path=ref_image,
                source_frame_paths=evidence_refs,
                visual_state_spec=visual_state_spec,
            )
        else:
            # A brand-new character has no previous state to preserve.
            front_img = await self.character_portraits_generator.generate_front_portrait(
                character=tmp_char,
                style=style,
                reference_image_path=None,
                source_frame_paths=evidence_refs,
            )
        front_path = os.path.join(version_dir, "front.png")
        front_img.save(front_path)

        side_path: Optional[str] = None
        back_path: Optional[str] = None
        base_side_path = (
            (base_state.portrait_paths or {}).get("side")
            if base_state is not None else None
        )
        base_back_path = (
            (base_state.portrait_paths or {}).get("back")
            if base_state is not None else None
        )
        # Supporting views already receive the accepted target-state front and
        # the previous matching view. Keep only the highest-detail evidence
        # image (region crop when available, otherwise the primary frame) so
        # the common three-reference provider budget is not exceeded.
        supporting_view_evidence = evidence_refs[-1:] if evidence_refs else None
        try:
            if _existing(base_side_path):
                side_img = await self.character_portraits_generator.generate_state_side_portrait(
                    character=tmp_char,
                    state_front_image_path=front_path,
                    prev_state_side_image_path=base_side_path,
                    source_frame_paths=supporting_view_evidence,
                    visual_state_spec=visual_state_spec,
                )
            else:
                side_img = await self.character_portraits_generator.generate_side_portrait(
                    character=tmp_char, front_image_path=front_path,
                )
            side_path = os.path.join(version_dir, "side.png")
            side_img.save(side_path)
        except Exception as e:
            logger.warning("side portrait generation failed: %s", e)
        try:
            if _existing(base_back_path):
                back_img = await self.character_portraits_generator.generate_state_back_portrait(
                    character=tmp_char,
                    state_front_image_path=front_path,
                    prev_state_back_image_path=base_back_path,
                    source_frame_paths=supporting_view_evidence,
                    visual_state_spec=visual_state_spec,
                )
            else:
                back_img = await self.character_portraits_generator.generate_back_portrait(
                    character=tmp_char, front_image_path=front_path,
                )
            back_path = os.path.join(version_dir, "back.png")
            back_img.save(back_path)
        except Exception as e:
            logger.warning("back portrait generation failed: %s", e)

        new_paths = dict(state.portrait_paths or {})
        new_paths["front"] = front_path
        if side_path:
            new_paths["side"] = side_path
        if back_path:
            new_paths["back"] = back_path
        state.portrait_paths = new_paths

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------

    async def _apply_environment(
        self,
        action: Dict,
        source_frame_paths: List[str],
        shot_idx: int,
        style: str,
        summary: Dict,
    ) -> None:
        atype = action["action_type"]
        tid = action.get("target_id")

        # Defence-in-depth: visual state generation always needs a source frame.
        src_resolved = _resolve_source_frame(action, source_frame_paths)
        needs_src = atype in ("ADD", "UPDATE")
        if needs_src and (src_resolved is None or not os.path.exists(src_resolved)):
            summary["ok"] = False
            summary["note"] = (
                f"skipped environment {atype}: no source frame available "
                "(visual memory actions require source-frame evidence)"
            )
            return

        if atype == "ADD" and tid is not None:
            summary["note"] = (
                "ADD with target_id is invalid; existing entries must use UPDATE"
            )
            return

        if atype == "UPDATE":
            entry = find_entry(tid, self.environment_memory)
            if entry is None:
                summary["note"] = f"UPDATE target not found: {tid}"
                return
            parsed_base_idx = _parse_required_target_state_idx(
                action, summary, memory_type="environment", target_id=tid,
            )
            if parsed_base_idx is None:
                return
            base_idx = parsed_base_idx
            base = next((s for s in entry.states if s.state_idx == base_idx), None)
            if base is None:
                summary["note"] = f"UPDATE: env base state_idx {base_idx} not found"
                return

        if atype == "UPDATE" and tid is not None:
            entry = find_entry(tid, self.environment_memory)
            if entry is None:
                summary["note"] = f"{atype} new-state target not found: {tid}"
                return
            new_idx = (max((s.state_idx for s in entry.states), default=-1)) + 1
            base_text = getattr(locals().get("base", None), "state_description", "")
            new_text = str(action.get("proposed_text") or base_text)
            img_path: Optional[str] = None
            try:
                safe = entry.identifier.replace(" ", "_") if entry.identifier else sanitize_filename(entry.name)
                version_dir = os.path.join(
                    self.env_dir, "images", safe,
                    f"state_{new_idx}", "version_0",
                )
                os.makedirs(version_dir, exist_ok=True)
                from interfaces.environment import EnvironmentInScene
                tmp_env = EnvironmentInScene(
                    idx=entry.environment_idx if entry.environment_idx >= 0 else 0,
                    identifier_in_scene=entry.identifier or entry.name,
                    location_type=entry.location_type,
                    static_features=entry.static_features,
                    state_description=new_text,
                    state_features={},
                )
                refs = _state_generation_refs(
                    base_ref_path=base.image_path,
                    action=action,
                    source_frame_paths=source_frame_paths,
                    output_dir=version_dir,
                )
                ref_image, evidence_refs = _state_generation_ref_parts(
                    base_ref_path=base.image_path,
                    refs=refs,
                )
                img = await self.environment_image_generator.generate_environment_image(
                    environment=tmp_env, style=style,
                    reference_image_path=ref_image,
                    source_frame_paths=evidence_refs,
                    visual_state_spec=(
                        action.get("visual_state_spec")
                        if isinstance(action.get("visual_state_spec"), dict)
                        else None
                    ),
                )
                img_path = os.path.join(version_dir, "environment.png")
                img.save(img_path)
            except Exception as e:
                logger.warning("Environment ADD-state image generation failed: %s", e)
            if not _existing(img_path):
                summary["ok"] = False
                summary["note"] = (
                    f"skipped environment {atype}: failed to generate "
                    f"state_{new_idx} image"
                )
                return
            st = EnvironmentStateInfo(
                state_idx=new_idx,
                state_label=action.get("state_label", "") or "",
                state_description=new_text,
                original_state_description=new_text,
                state_features={},
                image_path=img_path, version=0,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            st.original_state_features = dict(st.state_features)
            history_record = MemoryHistoryRecord(
                timestamp=datetime.now().isoformat(),
                shot_idx=shot_idx, event=atype,
                prev_value={"base_state_idx": base_idx}
                if atype == "UPDATE" else None,
                new_value={"state_idx": new_idx, "state_description": new_text,
                           "state_features": st.state_features,
                           "image_path": img_path},
                reasoning=str(action.get("reason", "")),
                source_frames=[src_resolved] if src_resolved else [],
            )
            entry.states.append(st)
            entry.updated_at_shot = shot_idx
            # NOTE: do NOT auto-advance active_state_idx for env either.
            # manager._sync_active_state_idx_from_maps handles it.
            entry.history.append(history_record)
            summary["ok"] = True
            summary["note"] = f"{atype} appended state_{new_idx} on env {tid}"
            summary["target_state_idx"] = new_idx
            return

        if atype == "ADD" and tid is None:
            # Brand-new environment entity.
            text = str(action.get("proposed_text", "") or "")
            raw_name = action.get("target_name") or (text[:60] if text else f"Environment_{shot_idx}")
            concise_name = await self._generate_concise_name(raw_name)
            safe = sanitize_filename(concise_name)
            entry_id = f"environment_{safe}"
            environment_idx = _next_available_memory_index(
                self.environment_memory,
                "environment_idx",
            )
            version_dir = os.path.join(
                self.env_dir, "images", safe,
                "state_0", "version_0",
            )
            os.makedirs(version_dir, exist_ok=True)
            img_path: Optional[str] = None
            try:
                from interfaces.environment import EnvironmentInScene
                tmp_env = EnvironmentInScene(
                    idx=environment_idx,
                    identifier_in_scene=safe,
                    location_type=str(action.get("location_type", "") or ""),
                    static_features=str(action.get("static_features", "") or text),
                    state_description=text,
                    state_features={},
                )
                refs = _state_generation_refs(
                    base_ref_path=None,
                    action=action,
                    source_frame_paths=source_frame_paths,
                    output_dir=version_dir,
                )
                ref_image, evidence_refs = _state_generation_ref_parts(
                    base_ref_path=None,
                    refs=refs,
                )
                img = await self.environment_image_generator.generate_environment_image(
                    environment=tmp_env, style=style,
                    reference_image_path=ref_image,
                    source_frame_paths=evidence_refs,
                    visual_state_spec=(
                        action.get("visual_state_spec")
                        if isinstance(action.get("visual_state_spec"), dict)
                        else None
                    ),
                )
                img_path = os.path.join(version_dir, "environment.png")
                img.save(img_path)
            except Exception as e:
                logger.warning("Environment ADD brand-new image generation failed: %s", e)
            if not _existing(img_path):
                summary["ok"] = False
                summary["note"] = "skipped environment ADD: failed to generate state_0 image"
                return
            st = EnvironmentStateInfo(
                state_idx=0, state_label="", state_description=text,
                original_state_description=text,
                state_features={},
                image_path=img_path, version=0,
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
            )
            st.original_state_features = dict(st.state_features)
            entry = EnvironmentMemoryEntry(
                entry_id=entry_id,
                environment_idx=environment_idx,
                identifier=safe,
                name=concise_name,
                version=0, status="active",
                created_at_shot=shot_idx, updated_at_shot=shot_idx,
                location_type=str(action.get("location_type", "") or ""),
                static_features=str(action.get("static_features", "") or text),
                state_description=text,
                image_path=img_path,
                active_state_idx=0,
                states=[st],
                history=[MemoryHistoryRecord(
                    timestamp=datetime.now().isoformat(),
                    shot_idx=shot_idx, event="ADD",
                    prev_value=None,
                    new_value={"entry_id": entry_id, "state_idx": 0,
                               "state_description": text,
                               "state_features": st.state_features,
                               "image_path": img_path},
                    reasoning=str(action.get("reason", "")),
                    source_frames=[src_resolved] if src_resolved else [],
                )],
            )
            self.environment_memory.append(entry)
            summary["ok"] = True
            summary["target_id"] = entry_id
            summary["note"] = f"ADD new environment entity {entry_id} state_0"
            return

        summary["note"] = f"environment {atype} not supported"

    # ------------------------------------------------------------------
    # Style (flat, text-only — UPDATE only rewrites style fields)
    # ------------------------------------------------------------------

    def _apply_style(
        self,
        action: Dict,
        source_frame_paths: List[str],
        shot_idx: int,
        summary: Dict,
    ) -> None:
        atype = action["action_type"]
        tid = action.get("target_id")
        if atype != "UPDATE":
            summary["note"] = f"style {atype} not supported"
            return
        entry = find_entry(tid, self.style_memory)
        if entry is None:
            summary["note"] = f"UPDATE target not found: {tid}"
            return
        prev = {
            "style_label": entry.style_label,
            "color_palette": entry.color_palette,
            "lighting_convention": getattr(entry, "lighting_convention", ""),
            "texture_style": getattr(entry, "texture_style", ""),
            "version": entry.version,
        }

        # Parse structured patch. ``proposed_text`` may be a dict, a JSON
        # string, or a plain text update.
        patch: Dict = {}
        pt = action.get("proposed_text")
        if isinstance(pt, dict):
            patch = pt
        elif isinstance(pt, str):
            try:
                import json as _json
                parsed = _json.loads(pt)
                if isinstance(parsed, dict):
                    patch = parsed
                else:
                    patch = {"color_palette": pt}
            except Exception:
                patch = {"color_palette": pt}
        # ``action.details`` may carry the structured patch too (set by
        # upstream callers that built MemoryAction).
        if isinstance(action.get("details"), dict):
            for k in ("style_label", "color_palette",
                      "lighting_convention", "texture_style"):
                if action["details"].get(k) and not patch.get(k):
                    patch[k] = action["details"][k]

        if patch.get("style_label"):
            entry.style_label = str(patch["style_label"])
        if patch.get("color_palette"):
            entry.color_palette = str(patch["color_palette"])
        if patch.get("lighting_convention") and hasattr(entry, "lighting_convention"):
            entry.lighting_convention = str(patch["lighting_convention"])
        if patch.get("texture_style") and hasattr(entry, "texture_style"):
            entry.texture_style = str(patch["texture_style"])

        entry.version += 1
        entry.updated_at_shot = shot_idx
        entry.history.append(MemoryHistoryRecord(
            timestamp=datetime.now().isoformat(),
            shot_idx=shot_idx, event="UPDATE",
            prev_value=prev,
            new_value={
                "style_label": entry.style_label,
                "color_palette": entry.color_palette,
                "lighting_convention": getattr(entry, "lighting_convention", ""),
                "texture_style": getattr(entry, "texture_style", ""),
                "version": entry.version,
            },
            reasoning=str(action.get("reason", "")),
            source_frames=[],
        ))
        summary["ok"] = True
        summary["note"] = f"UPDATE style {tid} v{entry.version}"
