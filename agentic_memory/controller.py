"""Fixed-slot memory inference for each generated clip.

The writer proposes writes from sampled frames, the verifier checks
their visual evidence, and the retriever selects references for the next shot.
The manager applies validated actions and persists the resulting state.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps
from agentic_memory.telemetry import emit, request_metrics, response_metrics

from agentic_memory.utils import (
    file_to_b64,
    save_frame,
    vlm_invoke_with_retry,
    vlm_media_type,
)
from agentic_memory.state_feature_schema import (
    complete_state_features,
    normalize_state_features,
    normalize_dynamic_state_features,
    uses_structured_state_features,
)
from agentic_memory.prompt_profiles import (
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS,
    normalize_memory_update_pipeline,
)
from agentic_memory.prompts import (
    COMPACT_MEMORY_GATE_PROMPT,
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT,
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_VERIFIER_PROMPT,
    TRAINABLE_SLIM_DIRECT_RETRIEVER_PROMPT,
    _apply_interactive_edit_prompt_policy,
    _apply_interactive_writer_edit_prompt_policy,
    _apply_interactive_story_context_prompt_policy,
    _apply_long_shot_prompt_policy,
)

from agentic_memory.prompts.slim import structured_fixed_slot_prompt

logger = logging.getLogger(__name__)

_FIXED_WRITER_MEMORY_TYPES = ("character", "environment", "noteworthy")
_FIXED_WRITER_WRITE_DECISION_ALIASES = frozenset({"ADD", "UPDATE", "DELETE"})


def _normalize_fixed_slot_writer_output(data: Any) -> Dict[str, Any]:
    """Flatten the fixed writer slots into the existing direct-write ABI.

    The raw model response remains available in the capture. This canonical
    representation keeps the three independent decisions for training/audit
    while adding ``type`` to each write for the existing manager validator.
    An operation-shaped decision alias (``ADD``, ``UPDATE``, or ``DELETE``)
    with a non-empty writes list is unambiguously a ``WRITE`` gate and is
    canonicalized accordingly. A malformed or contradictory slot still fails
    closed and contributes no writes.
    """
    raw = data if isinstance(data, dict) else {}
    slot_errors: List[str] = []
    if not isinstance(data, dict):
        slot_errors.append("response must be a JSON object with three category slots")
    unexpected_keys = sorted(
        str(key) for key in raw if key not in _FIXED_WRITER_MEMORY_TYPES
    )
    if unexpected_keys:
        slot_errors.append(
            "unexpected top-level keys: " + ", ".join(unexpected_keys)
        )

    fixed_slots: Dict[str, Dict[str, Any]] = {}
    writes: List[Any] = []
    canonicalization_events: List[Dict[str, str]] = []
    for memory_type in _FIXED_WRITER_MEMORY_TYPES:
        raw_slot = raw.get(memory_type)
        if not isinstance(raw_slot, dict):
            slot_errors.append(f"{memory_type} slot is missing or is not an object")
            fixed_slots[memory_type] = {"decision": "KEEP", "writes": []}
            continue

        decision = str(raw_slot.get("decision") or "").strip().upper()
        raw_writes = raw_slot.get("writes")
        if not isinstance(raw_writes, list):
            slot_errors.append(f"{memory_type}.writes must be a list")
            raw_writes = []
        if (
            decision in _FIXED_WRITER_WRITE_DECISION_ALIASES
            and raw_writes
        ):
            canonicalization_events.append({
                "category": memory_type,
                "from": decision,
                "to": "WRITE",
                "reason": "nonempty_writes_with_operation_decision_alias",
            })
            decision = "WRITE"
        if decision not in {"KEEP", "WRITE"}:
            slot_errors.append(
                f"{memory_type}.decision must be KEEP or WRITE, got {decision!r}"
            )
            fixed_slots[memory_type] = {"decision": "KEEP", "writes": []}
            continue
        if decision == "KEEP":
            if raw_writes:
                slot_errors.append(
                    f"{memory_type} KEEP slot must have an empty writes list"
                )
            fixed_slots[memory_type] = {"decision": "KEEP", "writes": []}
            continue
        if not raw_writes:
            slot_errors.append(
                f"{memory_type} WRITE slot must have a non-empty writes list"
            )
            fixed_slots[memory_type] = {"decision": "WRITE", "writes": []}
            continue

        canonical_slot_writes: List[Any] = []
        for index, raw_write in enumerate(raw_writes):
            if not isinstance(raw_write, dict):
                canonical_slot_writes.append(copy.deepcopy(raw_write))
                writes.append(copy.deepcopy(raw_write))
                slot_errors.append(
                    f"{memory_type}.writes[{index}] must be a JSON object"
                )
                continue
            slot_write = copy.deepcopy(raw_write)
            model_type = slot_write.pop("type", None)
            if model_type is not None:
                slot_errors.append(
                    f"{memory_type}.writes[{index}].type was ignored; the slot determines type"
                )
            canonical_slot_writes.append(copy.deepcopy(slot_write))
            flattened_write = copy.deepcopy(slot_write)
            flattened_write["type"] = memory_type
            writes.append(flattened_write)
        fixed_slots[memory_type] = {
            "decision": "WRITE",
            "writes": canonical_slot_writes,
        }

    normalized: Dict[str, Any] = {
        "fixed_slots": fixed_slots,
        "writes": writes,
    }
    if canonicalization_events:
        normalized["canonicalization_events"] = canonicalization_events
    if slot_errors:
        normalized["slot_errors"] = slot_errors
    return normalized


# ---------------------------------------------------------------------------
# Stage 0 — Frame harvest
# ---------------------------------------------------------------------------

STAGE0_OFFSETS = [0.10, 0.40, 0.60, 0.90]  # N=4 per second


def harvest_per_second_frames(
    video_path: str,
    frames_dir: str,
) -> Tuple[Dict[int, List[str]], float, int]:
    """Sample 4 frames per second from *video_path* and save them as PNGs.

    Returns
    -------
    (per_second, fps, duration_sec) where per_second[s] = [paths].
    """
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}, 0.0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = int(total / fps) if fps > 0 else 0
    if duration <= 0:
        cap.release()
        return {}, fps, 0

    os.makedirs(frames_dir, exist_ok=True)
    per_second: Dict[int, List[str]] = {s: [] for s in range(duration)}

    # Some provider mp4s do not support reliable OpenCV random frame seeking:
    # cap.set(CAP_PROP_POS_FRAMES, n) can silently return an earlier frame.
    # Decode sequentially once and save the target frame numbers as they pass.
    targets: Dict[int, List[Tuple[int, str]]] = {}
    for s in range(duration):
        for k, off in enumerate(STAGE0_OFFSETS):
            target = int(round((s + off) * fps))
            if target >= total:
                target = total - 1
            path = os.path.join(frames_dir, f"sec{s:02d}_f{k}.png")
            targets.setdefault(target, []).append((s, path))

    frame_idx = 0
    while frame_idx < total:
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break
        if frame_idx in targets:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            for sec, path in targets[frame_idx]:
                save_frame(img, path)
                per_second[sec].append(path)
        frame_idx += 1

    cap.release()
    return per_second, fps, duration


def build_second_mosaic(
    frame_paths: List[str],
    out_path: str,
    tile_long_edge: int = 480,
) -> Optional[str]:
    """Compose up to 4 frames into a 2×2 mosaic with f0/f1/f2/f3 corner labels.

    Tiles are uniformly sized and preserve the source aspect ratio via
    ``ImageOps.contain`` + letterboxing, so video frames (typically 16:9)
    are never distorted and every tile occupies identical (tile_w, tile_h)
    dimensions. Mosaic-level tile size is chosen from the mean source aspect
    so the final mosaic has minimal letterbox bars.

    Returns the output path, or ``None`` if input is empty.
    """
    if not frame_paths:
        return None
    imgs = []
    for p in frame_paths:
        try:
            imgs.append(Image.open(p).convert("RGB"))
        except Exception:
            continue
    if not imgs:
        return None

    # Uniform tile size matching the mean source aspect.
    ratios = [im.width / im.height for im in imgs if im.height > 0]
    src_aspect = (sum(ratios) / len(ratios)) if ratios else 1.0
    if src_aspect >= 1.0:
        tile_w = tile_long_edge
        tile_h = max(1, int(round(tile_long_edge / src_aspect)))
    else:
        tile_h = tile_long_edge
        tile_w = max(1, int(round(tile_long_edge * src_aspect)))

    tiles = []
    for im in imgs:
        contained = ImageOps.contain(im, (tile_w, tile_h), method=Image.LANCZOS)
        tile = Image.new("RGB", (tile_w, tile_h), (24, 24, 24))
        ox = (tile_w - contained.width) // 2
        oy = (tile_h - contained.height) // 2
        tile.paste(contained, (ox, oy))
        tiles.append(tile)

    # 2x2 grid (missing cells stay blank).
    cols = 2 if len(tiles) > 1 else 1
    rows = math.ceil(len(tiles) / cols)
    W, H = tile_w * cols, tile_h * rows
    canvas = Image.new("RGB", (W, H), (24, 24, 24))

    try:
        from PIL import ImageDraw
        draw = ImageDraw.Draw(canvas)
    except Exception:
        draw = None

    for idx, t in enumerate(tiles):
        r, c = idx // cols, idx % cols
        canvas.paste(t, (c * tile_w, r * tile_h))
        if draw is not None:
            draw.text((c * tile_w + 6, r * tile_h + 4), f"f{idx}", fill=(255, 220, 80))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)
    return out_path




# ---------------------------------------------------------------------------
# Small JSON helpers
# ---------------------------------------------------------------------------

def _strip_fences(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
    if raw.endswith("```"):
        raw = raw[: raw.rfind("```")]
    return raw.strip()


def _loose_json(raw: str) -> Any:
    """Parse JSON; fall back to extracting first {...} block."""
    raw = _strip_fences(raw)
    try:
        return json.loads(raw)
    except Exception:
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e > s:
            try:
                return json.loads(raw[s:e + 1])
            except Exception:
                pass
    raise ValueError(f"Could not parse JSON; raw (first 500): {raw[:500]}")


async def _vlm_json_with_retry(
    chat_model,
    messages,
    *,
    label: str,
    timeout: float = 180,
    max_attempts: int = 3,
    strict_json: bool = False,
    retry_parse_errors: bool = True,
) -> Any:
    """Call the VLM and parse JSON under the requested response policy.

    ``vlm_invoke_with_retry`` already retries on transport errors / empty
    responses. By default this wrapper also tolerates fenced/embedded JSON and
    resamples parse failures. Strict policy calls can disable both behaviors so
    runtime parsing matches a training completion contract exactly.
    """
    last_error: Optional[Exception] = None
    last_raw: str = ""
    for attempt in range(1, max_attempts + 1):
        try:
            emit("request", label=label, parse_attempt=attempt, **request_metrics(messages))
            resp = await vlm_invoke_with_retry(
                chat_model,
                messages,
                max_attempts=max_attempts,
                label=label,
                timeout=timeout,
            )
            emit("response", label=label, parse_attempt=attempt, **response_metrics(resp))
            last_raw = resp.content or ""
            if strict_json:
                return json.loads(last_raw.strip())
            return _loose_json(last_raw)
        except ValueError as e:
            emit("parse_error", label=label, parse_attempt=attempt,
                 fallback_reason=type(e).__name__, exhausted=attempt == max_attempts)
            # JSON parse failure — retry with a stronger reminder appended.
            last_error = e
            logger.warning(
                "%s JSON parse failed (attempt %d/%d): %s",
                label, attempt, max_attempts, e,
            )
            if retry_parse_errors and attempt < max_attempts:
                reminder = {
                    "role": "user",
                    "content": (
                        "Your previous reply could not be parsed as JSON. "
                        "Respond with a single JSON object only — no prose, "
                        "no markdown fences, no code blocks. Begin the reply "
                        "with '{' and end with '}'."
                    ),
                }
                messages = list(messages) + [reminder]
                continue
            raise
        except Exception as e:
            emit("call_failed", label=label, fallback_reason=type(e).__name__)
            # Transport / other errors — already retried inside
            # vlm_invoke_with_retry; propagate.
            last_error = e
            raise
    # Unreachable
    raise last_error if last_error else RuntimeError(f"{label} failed")


def _file_image_block(path: str, label: str) -> List[Dict]:
    """Return [text_label_block, image_url_block] for a local file path."""
    b64 = file_to_b64(path)
    if b64 is None:
        return [{"type": "text", "text": f"{label} (unreadable)"}]
    return [
        {"type": "text", "text": label},
        {"type": "image_url",
         "image_url": {"url": f"data:{vlm_media_type()};base64,{b64}"}},
    ]


def _capture_vlm_request(
    capture: Optional[Dict[str, Any]],
    *,
    system_prompt: str,
    content: List[Dict],
    media: List[Dict[str, str]],
    input_fields: Dict[str, Any],
) -> None:
    """Capture a path-based equivalent of the actual VLM request.

    The live request embeds images as base64 data URLs. Audit snapshots keep
    the same text block order but replace those large blobs with local paths.
    """
    if capture is None:
        return
    media_iter = iter(copy.deepcopy(media))
    logical_content: List[Dict[str, Any]] = []
    for item in content:
        if item.get("type") == "image_url":
            ref = next(media_iter, {"path": None, "label": "unmapped_image"})
            logical_content.append({"type": "image", **ref})
        else:
            logical_content.append(copy.deepcopy(item))
    capture.clear()
    capture.update({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": logical_content},
        ],
        "input_fields": copy.deepcopy(input_fields),
    })


def _clean_final_action_state_features(
    data: Dict,
    enabled: bool,
    full_dictionary_tracking: bool = True,
) -> Dict:
    """Normalize verifier proposed_state_features before downstream use/logging."""
    fa = (data or {}).get("final_action")
    if not isinstance(fa, dict):
        return data

    raw = fa.get("proposed_state_features")
    validation = dict(data.get("state_feature_validation") or {})

    def _record(
        *,
        memory_type: str,
        removed_keys: List[str],
        kept_keys: List[str],
        reason: str = "",
    ) -> None:
        validation.update({
            "memory_type": memory_type,
            "removed_keys": sorted(set(removed_keys)),
            "kept_keys": sorted(set(kept_keys)),
        })
        if reason:
            validation["reason"] = reason
        data["state_feature_validation"] = validation

    atype = str(fa.get("action_type") or "").upper()
    mtype = str(fa.get("memory_type") or "").lower()
    if not uses_structured_state_features(mtype, enabled):
        if raw is None:
            fa.pop("removed_state_feature_keys", None)
            return data
        removed = sorted(raw.keys()) if isinstance(raw, dict) else ["<non_dict>"]
        fa.pop("proposed_state_features", None)
        fa.pop("removed_state_feature_keys", None)
        data["final_action"] = fa
        _record(
            memory_type=str(fa.get("memory_type") or ""),
            removed_keys=removed,
            kept_keys=[],
            reason="structured_state_features_disabled_or_not_applicable",
        )
        return data

    if atype not in {"ADD", "UPDATE"}:
        if raw is None:
            fa.pop("removed_state_feature_keys", None)
            return data
        removed = sorted(raw.keys()) if isinstance(raw, dict) else ["<non_dict>"]
        fa.pop("proposed_state_features", None)
        fa.pop("removed_state_feature_keys", None)
        data["final_action"] = fa
        _record(
            memory_type=mtype,
            removed_keys=removed,
            kept_keys=[],
            reason="state_features_not_applicable_to_final_action",
        )
        return data

    if raw is None:
        fa.pop("proposed_state_features", None)
        fa.pop("removed_state_feature_keys", None)
        data["final_action"] = fa
        _record(
            memory_type=mtype,
            removed_keys=[],
            kept_keys=[],
            reason="proposed_state_features_missing",
        )
        return data

    if not isinstance(raw, dict):
        fa.pop("proposed_state_features", None)
        fa.pop("removed_state_feature_keys", None)
        data["final_action"] = fa
        _record(
            memory_type=mtype,
            removed_keys=["<non_dict>"],
            kept_keys=[],
            reason="proposed_state_features_must_be_object",
        )
        return data

    if full_dictionary_tracking:
        fa.pop("removed_state_feature_keys", None)
        normalized = complete_state_features(mtype, raw)
        partial = normalize_state_features(mtype, raw)
        removed_keys = [key for key in raw.keys() if key not in partial]
        filled_null_keys = [
            key for key, value in normalized.items()
            if key not in partial and value is None
        ]
    else:
        normalized = normalize_dynamic_state_features(raw)
        removed_keys = [str(key) for key in raw.keys() if key not in normalized]
        filled_null_keys = []
        raw_retired = fa.get("removed_state_feature_keys")
        valid_retired = [
            key for key in (raw_retired or [])
            if isinstance(key, str)
            and key in normalize_dynamic_state_features({key: None})
        ] if isinstance(raw_retired, list) else []
        if isinstance(raw_retired, list):
            # An explicit empty list cancels the writer's proposed removals.
            fa["removed_state_feature_keys"] = list(dict.fromkeys(valid_retired))
        else:
            fa.pop("removed_state_feature_keys", None)
    fa["proposed_state_features"] = normalized
    data["final_action"] = fa
    if removed_keys or normalized != raw:
        _record(
            memory_type=mtype,
            removed_keys=removed_keys,
            kept_keys=list(normalized.keys()),
            reason="normalized_after_verifier",
        )
        validation = dict(data.get("state_feature_validation") or {})
        validation["filled_null_keys"] = sorted(set(filled_null_keys))
        data["state_feature_validation"] = validation
    return data


# ---------------------------------------------------------------------------
# retriever — storyboard sync
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class AgenticMemoryController:
    """VLM wrapper. Stateless except for the chat_model handle."""

    def __init__(
        self,
        chat_model,
        stage_action_chat_model=None,
        writer_chat_model=None,
        verifier_chat_model=None,
        retriever_chat_model=None,
        enable_noteworthy_boundary_controls: bool = False,
        interactive_benchmark_generation: bool = False,
        memory_update_pipeline: str = TRAINABLE_SLIM_DIRECT_FIXED_SLOTS,
    ):
        self.chat_model = chat_model
        self.stage_action_chat_model = stage_action_chat_model or chat_model
        self.writer_chat_model = writer_chat_model
        self.verifier_chat_model = verifier_chat_model
        self.retriever_chat_model = retriever_chat_model
        self.enable_noteworthy_boundary_controls = enable_noteworthy_boundary_controls
        self.interactive_benchmark_generation = bool(interactive_benchmark_generation)
        normalize_memory_update_pipeline(memory_update_pipeline)

    def _retriever_sync_prompt(self) -> str:
        return _apply_interactive_edit_prompt_policy(
            TRAINABLE_SLIM_DIRECT_RETRIEVER_PROMPT, self.interactive_benchmark_generation
        )

    def _story_visual_context_heading(self) -> str:
        if self.interactive_benchmark_generation:
            return "[story_visual_context — available revealed shot visual_desc only]"
        return "[story_visual_context — all shot visual_desc only]"

    async def compact_memory_gate(
        self,
        *,
        shot_idx: int,
        shot_visual_desc: str,
        state_maps: Dict,
        memory_text: str,
        story_visual_context: str,
    ) -> Dict:
        """Conservative pre-sampling gate for compact runtime memory."""
        content = [{
            "type": "text",
            "text": (
                f"[shot_idx] {shot_idx}\n\n"
                f"[current_shot_visual_desc]\n{shot_visual_desc}\n\n"
                f"[state_maps — entity states for this shot's first frame]\n"
                f"{json.dumps(state_maps, ensure_ascii=False, indent=2)}\n\n"
                f"[memory_text — current index and relevant full states, or full bank]\n"
                f"{memory_text}\n\n"
                f"{self._story_visual_context_heading()}\n"
                f"{story_visual_context}\n"
            ),
        }]
        try:
            system = _apply_interactive_story_context_prompt_policy(
                COMPACT_MEMORY_GATE_PROMPT,
                self.interactive_benchmark_generation,
            )
            data = await _vlm_json_with_retry(
                self.chat_model,
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                label=f"Compact memory gate shot{shot_idx}",
                timeout=120,
            )
            data.setdefault("should_run_memory_update", True)
            data.setdefault("reason", "")
            data.setdefault("potential_memory_types", [])
            return data
        except Exception as e:
            logger.warning("Compact memory gate failed shot=%s: %s", shot_idx, e)
            return {
                "should_run_memory_update": True,
                "reason": f"gate_error: {e}",
                "potential_memory_types": ["character", "environment", "noteworthy"],
                "error": str(e),
            }

    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Writer — fixed-slot memory proposals
    # ------------------------------------------------------------------

    async def writer_scan(
        self,
        *,
        mosaic_paths: List[str],
        current_shot_context: Optional[Dict[str, Any]] = None,
        compact_mode: bool = False,
        current_shot_memory_ref_mosaics: Optional[List[Tuple[str, str]]] = None,
        structured_state_features: bool = False,
        full_dictionary_tracking: bool = True,
        long_shot_context: bool = False,
        direct_input: Optional[Dict[str, Any]] = None,
        capture_input: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        """Run one writer VLM call. Returns parsed dict."""
        if not isinstance(direct_input, dict):
            raise ValueError(
                "direct-write writer requires direct_input"
            )
        system = TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_WRITER_PROMPT
        if structured_state_features:
            system = structured_fixed_slot_prompt(
                role="writer",
                full_dictionary=full_dictionary_tracking,
                interactive=self.interactive_benchmark_generation,
            )
        system = _apply_long_shot_prompt_policy(
            system,
            long_shot_context,
            role="writer",
        )
        system = _apply_interactive_writer_edit_prompt_policy(
            system,
            self.interactive_benchmark_generation,
        )
        current_shot_context = current_shot_context or {}
        shot_label = current_shot_context.get("idx", "?")

        text_parts = [json.dumps(direct_input, ensure_ascii=False, indent=2)]
        content: List[Dict] = [{"type": "text", "text": "".join(text_parts)}]

        # Attach per-second mosaics.
        if mosaic_paths:
            content.append({"type": "text", "text": "[per-second mosaics]"})
            for p in mosaic_paths:
                label = os.path.basename(p)
                content += _file_image_block(p, f"[mosaic {label}]")

        # Attach visual references for the current shot.
        if current_shot_memory_ref_mosaics:
            content.append({"type": "text", "text": "[current-shot memory reference mosaics]"})
            for path, tag in current_shot_memory_ref_mosaics:
                content += _file_image_block(path, tag)

        media: List[Dict[str, str]] = []
        media.extend(
            {"path": p, "label": f"mosaic {os.path.basename(p)}", "group": "per_second_mosaics"}
            for p in mosaic_paths or []
        )
        media.extend(
            {"path": path, "label": tag, "group": "current_shot_memory_refs"}
            for path, tag in current_shot_memory_ref_mosaics or []
        )
        capture_fields = {
            "schema_version": 4,
            "output_contract": "fixed_three_slots_v1",
            "round_label": "A",
            "compact_mode": compact_mode,
            "long_shot_context": long_shot_context,
            "direct_input": copy.deepcopy(direct_input),
        }
        _capture_vlm_request(
            capture_input,
            system_prompt=system,
            content=content,
            media=media,
            input_fields=capture_fields,
        )

        try:
            request_messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ]
            data = await _vlm_json_with_retry(
                self.writer_chat_model or self.stage_action_chat_model,
                request_messages,
                label=f"writer shot{shot_label}",
                timeout=180,
            )
            normalized = _normalize_fixed_slot_writer_output(data)
            raw_response_attempts = [copy.deepcopy(data)]
            # Accepted operation-shaped decision aliases are canonicalized
            # above. Give any remaining structural/semantic violations two
            # focused correction attempts before accepting the existing
            # fail-closed result.
            for contract_attempt in range(1, 3):
                slot_errors = normalized.get("slot_errors") or []
                if not slot_errors:
                    break
                logger.warning(
                    "writer shot=%s fixed-slot contract attempt=%s "
                    "requires correction: %s",
                    shot_label,
                    contract_attempt,
                    "; ".join(slot_errors),
                )
                correction = (
                    "Your previous JSON violated the fixed-three-slot "
                    "output contract:\n- "
                    + "\n- ".join(slot_errors)
                    + "\nRegenerate the complete JSON object. Every "
                    "category must be present. Emit canonical slot "
                    "decisions \"KEEP\" or \"WRITE\". The controller "
                    "accepts ADD, UPDATE, or DELETE as WRITE aliases only "
                    "when writes is non-empty, but prefer \"WRITE\". Use "
                    "decision \"WRITE\" for a "
                    "slot with non-empty writes and decision \"KEEP\" "
                    "with writes=[] otherwise. Preserve any "
                    "evidence-supported intended writes. Return JSON only."
                )
                retry_messages = request_messages + [
                    {
                        "role": "assistant",
                        "content": json.dumps(data, ensure_ascii=False),
                    },
                    {"role": "user", "content": correction},
                ]
                data = await _vlm_json_with_retry(
                    self.writer_chat_model or self.stage_action_chat_model,
                    retry_messages,
                    label=(
                        f"writer shot{shot_label} "
                        f"contract_retry{contract_attempt}"
                    ),
                    timeout=180,
                )
                raw_response_attempts.append(copy.deepcopy(data))
                normalized = _normalize_fixed_slot_writer_output(data)
            if capture_input is not None:
                capture_input["raw_response"] = copy.deepcopy(data)
                if len(raw_response_attempts) > 1:
                    capture_input["raw_response_attempts"] = (
                        raw_response_attempts
                    )
                    capture_input["contract_retry_count"] = (
                        len(raw_response_attempts) - 1
                    )
            if normalized.get("slot_errors"):
                logger.warning(
                    "writer shot=%s fixed-slot normalization warnings "
                    "after retries: %s",
                    shot_label,
                    "; ".join(normalized["slot_errors"]),
                )
            elif len(raw_response_attempts) > 1:
                logger.info(
                    "writer shot=%s fixed-slot contract recovered after "
                    "%s correction attempt(s).",
                    shot_label,
                    len(raw_response_attempts) - 1,
                )
            if capture_input is not None:
                capture_input["response"] = copy.deepcopy(normalized)
            return normalized
            # Basic normalization.
        except Exception as e:
            logger.warning("writer failed shot=%s: %s", shot_label, e)
            emit("stage_fallback", role="writer", shot_idx=shot_label,
                 fallback_reason=type(e).__name__, output_policy="empty_updates")
            data = _normalize_fixed_slot_writer_output({})
            data["error"] = str(e)
            if capture_input is not None:
                capture_input["response"] = copy.deepcopy(data)
            return data

    # ------------------------------------------------------------------
    # verifier — per-proposal verify (single call; use asyncio.gather at caller)
    # ------------------------------------------------------------------

    async def verifier_verify(
        self,
        *,
        shot_idx: int,
        proposal: Dict,
        source_frame_paths: List[str],
        memory_ref_images: List[Tuple[str, str]],
        story_visual_context: str,
        planned_future_noteworthy_text: str = "",
        structured_state_features: bool = False,
        full_dictionary_tracking: bool = True,
        long_shot_context: bool = False,
        capture_input: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        """Verify one proposal. Returns {"verdict","final_action","reason"}."""
        evidence_context_text = (
            "Compact mode: this proposal was produced directly from "
            "per-second mosaics. Its supporting_seconds select the source "
            "frames attached below."
        )

        content: List[Dict] = [{
            "type": "text",
            "text": (
                f"[shot_idx] {shot_idx}\n\n"
                f"[frames_attached] {len(source_frame_paths)}\n\n"
                f"[proposal]\n{json.dumps(proposal, ensure_ascii=False, indent=2)}\n\n"
                f"[compact_evidence_context]\n{evidence_context_text}\n\n"
                f"{self._story_visual_context_heading()}\n{story_visual_context}\n"
                + (
                    "\n[planned_future_noteworthy — placeholder entries with no usable state/image yet]\n"
                    f"{planned_future_noteworthy_text}\n"
                    if planned_future_noteworthy_text else ""
                )
            ),
        }]

        if source_frame_paths:
            content.append({"type": "text", "text": "[supporting source frames]"})
            for p in source_frame_paths:
                content += _file_image_block(p, f"[src {os.path.basename(p)}]")
        else:
            content.append({"type": "text", "text": (
                "[supporting source frames]\n(NONE — 0 source frames attached. "
                "Per the NO-EVIDENCE HARD RULE you MUST REJECT or MODIFY to "
                "action_type=NONE.)"
            )})

        if memory_ref_images:
            content.append({"type": "text", "text": "[memory reference images]"})
            for path, tag in memory_ref_images:
                content += _file_image_block(path, f"[{tag}]")


        try:
            base_prompt = TRAINABLE_SLIM_DIRECT_FIXED_SLOTS_VERIFIER_PROMPT
            if structured_state_features:
                base_prompt = structured_fixed_slot_prompt(
                    role="verifier",
                    full_dictionary=full_dictionary_tracking,
                    interactive=self.interactive_benchmark_generation,
                )
            base_prompt = _apply_long_shot_prompt_policy(
                base_prompt,
                long_shot_context,
                role="verifier",
            )
            system = base_prompt
            system = _apply_interactive_story_context_prompt_policy(
                system,
                self.interactive_benchmark_generation,
            )
            media = [
                {"path": p, "label": f"src {os.path.basename(p)}", "group": "supporting_source_frames"}
                for p in source_frame_paths or []
            ]
            media.extend(
                {"path": path, "label": tag, "group": "memory_reference_images"}
                for path, tag in memory_ref_images or []
            )
            _capture_vlm_request(
                capture_input,
                system_prompt=system,
                content=content,
                media=media,
                input_fields={
                    "shot_idx": shot_idx,
                    "proposal": proposal,
                    "source_frame_paths": source_frame_paths,
                    "memory_ref_images": memory_ref_images,
                    "story_visual_context": story_visual_context,
                    "planned_future_noteworthy_text": planned_future_noteworthy_text,
                    "compact_mode": True,
                    "structured_state_features": structured_state_features,
                    "full_dictionary_tracking": full_dictionary_tracking,
                    "long_shot_context": long_shot_context,
                },
            )
            data = await _vlm_json_with_retry(
                self.verifier_chat_model or self.stage_action_chat_model,
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                label=f"verifier shot{shot_idx} {proposal.get('id','?')}",
                timeout=180,
            )
            if capture_input is not None:
                capture_input["raw_response"] = copy.deepcopy(data)
            data.setdefault("verdict", "REJECT")
            data.setdefault("final_action", None)
            data.setdefault("reason", "")
            data = _clean_final_action_state_features(
                data,
                structured_state_features,
                full_dictionary_tracking,
            )
            # Hard-enforce NO-EVIDENCE rule in case the VLM disobeys.
            fa = data.get("final_action") or {}
            fa_action_type = (fa.get("action_type") or "").upper()
            content_action = fa_action_type in ("ADD", "UPDATE")
            if not source_frame_paths and data.get("verdict") in ("APPROVE", "MODIFY") and content_action:
                logger.warning(
                    "verifier shot=%s prop=%s: VLM approved/modified without source frames; "
                    "downgrading to REJECT.",
                    shot_idx, proposal.get("id"),
                )
                data["verdict"] = "REJECT"
                data["final_action"] = None
                data["reason"] = (
                    "no-evidence-guard: no [src ...] frames were attached; "
                    + (data.get("reason") or "")
                )
            # Hard-enforce NOTEWORTHY-SCOPE rule: render-defect-style names
            # must never become a noteworthy entry even if the VLM slipped
            # through. Check the proposed name / id for telltale tokens.
            fa = data.get("final_action") or {}
            if (fa.get("memory_type") == "noteworthy"
                    and (fa.get("action_type") or "").upper() in ("ADD", "UPDATE")
                    and data.get("verdict") in ("APPROVE", "MODIFY")):
                name_text = " ".join(filter(None, [
                    str(fa.get("target_name") or ""),
                    str(fa.get("target_id") or ""),
                    str(proposal.get("target_name") or ""),
                    str(proposal.get("target_id") or ""),
                ])).lower()
                defect_tokens = (
                    "render_defect", "static_hold", "ghosting",
                    "discrepancy", "duplicated_finger", "duplicate_finger",
                    "melt_face", "watermark", "motion_missing",
                    "not_moving", "not moving", "render defect",
                    "generation_artifact", "rendering_error",
                )
                if any(tok in name_text for tok in defect_tokens):
                    logger.warning(
                        "verifier shot=%s prop=%s: noteworthy name looks like "
                        "a render-defect (%r); downgrading to REJECT.",
                        shot_idx, proposal.get("id"), name_text,
                    )
                    data["verdict"] = "REJECT"
                    data["final_action"] = None
                    data["reason"] = (
                        "noteworthy-scope-guard: noteworthy entries cannot "
                        "describe render defects. "
                        + (data.get("reason") or "")
                    )
            data = _clean_final_action_state_features(
                data,
                structured_state_features,
                full_dictionary_tracking,
            )
            fa = data.get("final_action") or {}
            if (
                data.get("verdict") in ("APPROVE", "MODIFY")
                and fa.get("memory_type") == "style"
                and (fa.get("action_type") or "").upper() in ("ADD", "UPDATE")
            ):
                fa["source_frame_for_state"] = None
                fa.pop("source_region_for_state", None)
                fa.pop("visual_state_spec", None)
                data["final_action"] = fa
            if capture_input is not None:
                capture_input["response"] = copy.deepcopy(data)
            return data
        except Exception as e:
            logger.warning("verifier failed shot=%s prop=%s: %s",
                           shot_idx, proposal.get("id"), e)
            emit("stage_fallback", role="verifier", shot_idx=shot_idx, proposal_id=proposal.get("id"),
                 fallback_reason=type(e).__name__, output_policy="reject")
            data = {"verdict": "REJECT", "final_action": None,
                    "reason": f"verify_error: {e}"}
            if capture_input is not None:
                capture_input["response"] = copy.deepcopy(data)
            return data

    # ------------------------------------------------------------------
    # retriever — storyboard sync (single call)
    # ------------------------------------------------------------------

    async def retriever_storyboard_sync(
        self,
        *,
        shot_idx: int,
        direct_input: Optional[Dict[str, Any]] = None,
        capture_input: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        if not isinstance(direct_input, dict):
            raise ValueError(
                "direct-write retriever requires direct_input"
            )
        content = [{
            "type": "text",
            "text": json.dumps(direct_input, ensure_ascii=False, indent=2),
        }]
        system = self._retriever_sync_prompt()
        capture_fields = {
            "schema_version": 3,
            "output_contract": "fixed_three_selection_slots_v1",
            "direct_input": copy.deepcopy(direct_input),
        }
        capture_media: List[Dict[str, str]] = []

        _capture_vlm_request(
            capture_input,
            system_prompt=system,
            content=content,
            media=capture_media,
            input_fields=capture_fields,
        )

        try:
            data = await _vlm_json_with_retry(
                self.retriever_chat_model or self.stage_action_chat_model,
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                label=f"retriever shot{shot_idx}",
                timeout=180,
                # The retriever policy is trained with a strict one-completion
                # parser. Preserve network retries, but do not strip fences,
                # extract embedded objects, or resample malformed completions.
                strict_json=True,
                retry_parse_errors=False,
            )
            if capture_input is not None:
                capture_input["raw_response"] = copy.deepcopy(data)
            if capture_input is not None:
                capture_input["response"] = copy.deepcopy(data)
            return data
        except Exception as e:
            logger.warning("retriever failed shot=%s: %s", shot_idx, e)
            emit("stage_fallback", role="retriever", shot_idx=shot_idx,
                 fallback_reason=type(e).__name__, output_policy="empty_plan_for_repair")
            data = {"error": str(e)}
            if capture_input is not None:
                capture_input["response"] = copy.deepcopy(data)
            return data

