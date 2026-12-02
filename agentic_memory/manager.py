"""
Agentic Memory Manager — thin orchestrator.

Inherits focused Mixins for storage, initialization, queries, and handlers.
Owns the four memory stores and drives the sampling through retrieval process_shot pipeline.
"""

import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from utils.role_names import numbered_name, role_fields
from utils.image import (
    MOSAIC_LAYOUT_DESCRIPTIONS,
    MOSAIC_POSITION_LABELS,
    create_mosaic_image,
)

from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    EnvironmentMemoryEntry,
    MemoryControllerResponse,
    NoteworthyMemoryEntry,
    StyleMemoryEntry,
)
from interfaces.character import CharacterInScene
from interfaces.environment import EnvironmentInScene
from interfaces.shot_description import ShotBriefDescription, ShotDescription

from .controller import (
    AgenticMemoryController,
    build_second_mosaic,
    harvest_per_second_frames,
)
from .storage import StorageMixin, _CLS_MAP
from .initializer import InitializerMixin
from .query import QueryMixin
from .handler import HandlerMixin
from .telemetry import record_memory_calls
from .state_feature_schema import (
    complete_state_features,
    dynamic_state_feature_changed_keys,
    merge_dynamic_state_features,
    normalize_character_state_features,
    normalize_dynamic_state_features,
    state_feature_changed_keys,
    uses_structured_state_features,
)
from .prompt_profiles import (
    TRAINABLE_SLIM_DIRECT_FIXED_SLOTS,
    normalize_memory_update_pipeline,
)

logger = logging.getLogger(__name__)


def _source_frame_time_key(path: str) -> Tuple[int, int, str]:
    """Sort sampled frame paths by second/frame when names contain secXX_fY."""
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
    if "_f" in name:
        suffix = name.split("_f", 1)[1]
        digits = []
        for ch in suffix:
            if not ch.isdigit():
                break
            digits.append(ch)
        if digits:
            frame = int("".join(digits))
    return sec, frame, name


def _proposal_source_frames(proposal: Dict, frames_by_second: Dict[int, List[str]]) -> List[str]:
    """Collect unique frames from the writer's evidence seconds, in time order."""
    paths: List[str] = []
    for second in proposal.get("supporting_seconds") or []:
        try:
            second = int(second)
        except (TypeError, ValueError):
            continue
        for path in frames_by_second.get(second) or []:
            if path not in paths:
                paths.append(path)
    return sorted(paths, key=_source_frame_time_key)


def _memory_alias_key(value: Any) -> str:
    """Normalize memory ids/names for deterministic alias matching."""
    text = str(value or "").strip().lower()
    return re.sub(r"[^a-z0-9]+", "", text)


def _normalize_memory_type(value: Any) -> Optional[str]:
    text = str(value or "").strip().lower()
    aliases = {
        "char": "character",
        "character": "character",
        "environment": "environment",
        "env": "environment",
        "location": "environment",
        "noteworthy": "noteworthy",
        "object": "noteworthy",
        "prop": "noteworthy",
        "trace": "noteworthy",
        "detail": "noteworthy",
        "style": "style",
    }
    return aliases.get(text)


def _normalize_exact_state_text(value: Any) -> str:
    """Canonicalize layout-only whitespace for exact state-text comparison.

    This intentionally does not lowercase, strip punctuation, or perform a
    semantic comparison. The hard guard is only for text that is otherwise
    identical, so differently worded states remain available for later
    semantic-quality analysis.
    """
    return " ".join(str(value or "").split())


class AgenticMemoryManager(
    StorageMixin,
    InitializerMixin,
    QueryMixin,
    HandlerMixin,
):
    """Manages four memory stores with JSON persistence."""

    def __init__(
        self,
        chat_model,
        image_generator,
        character_portraits_generator,
        environment_image_generator,
        noteworthy_image_generator,
        working_dir: str,
        sample_interval: int = 5,
        enable_noteworthy_boundary_controls: bool = False,
        enable_structured_state_features: bool = False,
        enable_full_dictionary_tracking: bool = True,
        stage_action_chat_model=None,
        writer_chat_model=None,
        verifier_chat_model=None,
        retriever_chat_model=None,
        interactive_benchmark_generation: bool = False,
        save_training_data: bool = True,
        memory_update_pipeline: str = TRAINABLE_SLIM_DIRECT_FIXED_SLOTS,
    ):
        self.chat_model = chat_model
        self.stage_action_chat_model = stage_action_chat_model or chat_model
        self.writer_chat_model = writer_chat_model
        self.verifier_chat_model = verifier_chat_model
        self.retriever_chat_model = retriever_chat_model
        self.image_generator = image_generator
        self.character_portraits_generator = character_portraits_generator
        self.environment_image_generator = environment_image_generator
        self.noteworthy_image_generator = noteworthy_image_generator
        self.working_dir = working_dir
        self.sample_interval = sample_interval
        normalize_memory_update_pipeline(memory_update_pipeline)
        self.enable_noteworthy_boundary_controls = bool(enable_noteworthy_boundary_controls)
        self.enable_structured_state_features = bool(enable_structured_state_features)
        self.enable_full_dictionary_tracking = bool(enable_full_dictionary_tracking)
        self.interactive_benchmark_generation = bool(interactive_benchmark_generation)
        self.save_training_data = bool(save_training_data)
        self._interactive_edits_by_shot_idx: Dict[int, List[Dict[str, Any]]] = {}

        # Root directory for agentic memory
        self.memory_dir = os.path.join(working_dir, "agentic_memory")

        # Sub-directories
        self.char_dir = os.path.join(self.memory_dir, "character_memory")
        self.env_dir = os.path.join(self.memory_dir, "environment_memory")
        self.style_dir = os.path.join(self.memory_dir, "style_memory")
        self.noteworthy_dir = os.path.join(self.memory_dir, "noteworthy_memory")
        self.archive_dir = os.path.join(self.memory_dir, "archive")

        for d in [
            self.char_dir, os.path.join(self.char_dir, "portraits"),
            os.path.join(self.char_dir, "voice_samples"),
            self.env_dir, os.path.join(self.env_dir, "images"),
            self.style_dir,
            self.noteworthy_dir,
            self.archive_dir,
        ]:
            os.makedirs(d, exist_ok=True)

        # In-memory stores
        self.character_memory: List[CharacterMemoryEntry] = []
        self.environment_memory: List[EnvironmentMemoryEntry] = []
        self.style_memory: List[StyleMemoryEntry] = []
        self.noteworthy_memory: List[NoteworthyMemoryEntry] = []

        # Sub-agents
        self.controller = AgenticMemoryController(
            chat_model=chat_model,
            stage_action_chat_model=self.stage_action_chat_model,
            writer_chat_model=self.writer_chat_model,
            verifier_chat_model=self.verifier_chat_model,
            retriever_chat_model=self.retriever_chat_model,
            enable_noteworthy_boundary_controls=self.enable_noteworthy_boundary_controls,
            interactive_benchmark_generation=self.interactive_benchmark_generation,
        )
        from agents.style_anchor_extractor import StyleAnchorExtractor
        self.style_extractor = StyleAnchorExtractor(chat_model=chat_model)

        # Load existing registries if present
        self._load_all()

    def set_interactive_edits(self, edits: List[Dict[str, Any]]) -> None:
        grouped: Dict[int, List[Dict[str, Any]]] = {}
        if self.interactive_benchmark_generation:
            for edit in edits or []:
                grouped.setdefault(int(edit["apply_before_shot_idx"]), []).append(dict(edit))
        self._interactive_edits_by_shot_idx = grouped

    def _interactive_edits_for_shot(self, shot_idx: int) -> List[Dict[str, Any]]:
        if not self.interactive_benchmark_generation:
            return []
        return [
            dict(edit)
            for edit in self._interactive_edits_by_shot_idx.get(int(shot_idx), [])
        ]

    def _active_interactive_edits_for_shot(
        self,
        shot_idx: int,
    ) -> List[Dict[str, Any]]:
        """Return cumulative edit constraints effective by ``shot_idx`` only."""
        if not self.interactive_benchmark_generation:
            return []
        active: List[Dict[str, Any]] = []
        for effective_idx in sorted(self._interactive_edits_by_shot_idx):
            if int(effective_idx) > int(shot_idx):
                break
            active.extend(
                dict(edit)
                for edit in self._interactive_edits_by_shot_idx[effective_idx]
            )
        return active

    def _memory_complete_path(self, shot_mem_dir: str) -> str:
        return os.path.join(shot_mem_dir, "memory_complete.json")

    def _registry_snapshot_dir(self, shot_mem_dir: str) -> str:
        return os.path.join(shot_mem_dir, "registry_snapshot")

    def _registry_snapshot_path(self, shot_mem_dir: str, mem_type: str) -> str:
        return os.path.join(self._registry_snapshot_dir(shot_mem_dir), f"{mem_type}_registry.json")

    def _registry_snapshot_payload(self, mem_type: str) -> Dict[str, List[Dict]]:
        stores = {
            "character": self.character_memory,
            "environment": self.environment_memory,
            "style": self.style_memory,
            "noteworthy": self.noteworthy_memory,
        }
        entries = [e.model_dump() for e in stores[mem_type]]
        if (
            mem_type == "noteworthy"
            and not getattr(self, "enable_noteworthy_boundary_controls", False)
        ):
            boundary_keys = {
                "attached_character",
                "is_worn",
                "mirrors_character_state_idx",
                "associated_environment",
                "scope_class",
            }
            for entry in entries:
                for state in entry.get("states") or []:
                    for key in boundary_keys:
                        state.pop(key, None)
        return {"entries": entries}

    def _training_data_root(self, shot_idx: int) -> str:
        return os.path.join(self.working_dir, "shots", str(shot_idx), "training_data")

    @staticmethod
    def _write_json_atomic(path: str, payload: Any) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    def _training_memory_payload(self, *, shot_idx: int, stage: str) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "shot_idx": shot_idx,
            "stage": stage,
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "memory_text": self._build_memory_text(),
            "registries": {
                mem_type: self._registry_snapshot_payload(mem_type)
                for mem_type in ("character", "environment", "style", "noteworthy")
            },
        }

    def _save_training_memory_snapshot(self, *, shot_idx: int, stage: str) -> None:
        if not self.save_training_data:
            return
        path = os.path.join(
            self._training_data_root(shot_idx), stage, "memory_bank_before.json",
        )
        self._write_json_atomic(
            path,
            self._training_memory_payload(shot_idx=shot_idx, stage=stage),
        )

    def _stabilize_training_media(self, payload: Dict[str, Any], training_root: str) -> Dict[str, Any]:
        """Copy temporary media into the shot and rewrite all matching paths."""
        out = copy.deepcopy(payload)
        path_map: Dict[str, str] = {}

        def _collect(value: Any) -> None:
            if isinstance(value, dict):
                if value.get("type") == "image" and isinstance(value.get("path"), str):
                    source = value["path"]
                    source_real = os.path.realpath(source)
                    working_real = os.path.realpath(self.working_dir)
                    try:
                        stable = os.path.commonpath([source_real, working_real]) == working_real
                    except ValueError:
                        stable = False
                    if stable or not os.path.isfile(source):
                        path_map[source] = source
                    else:
                        digest = hashlib.sha1(source_real.encode("utf-8")).hexdigest()[:10]
                        dest_dir = os.path.join(training_root, "media", "source_frames")
                        os.makedirs(dest_dir, exist_ok=True)
                        dest = os.path.join(dest_dir, f"{digest}_{os.path.basename(source)}")
                        if not os.path.exists(dest):
                            shutil.copy2(source, dest)
                        path_map[source] = dest
                for child in value.values():
                    _collect(child)
            elif isinstance(value, list):
                for child in value:
                    _collect(child)

        def _rewrite(value: Any) -> Any:
            if isinstance(value, str):
                return path_map.get(value, value)
            if isinstance(value, list):
                return [_rewrite(child) for child in value]
            if isinstance(value, tuple):
                return [_rewrite(child) for child in value]
            if isinstance(value, dict):
                rewritten = {key: _rewrite(child) for key, child in value.items()}
                if rewritten.get("type") == "image" and isinstance(rewritten.get("path"), str):
                    try:
                        rewritten["relative_path"] = os.path.relpath(
                            rewritten["path"], self.working_dir,
                        )
                    except ValueError:
                        pass
                return rewritten
            return value

        _collect(out)
        return _rewrite(out)

    def _save_training_call(
        self,
        *,
        shot_idx: int,
        stage: str,
        call_name: str,
        capture: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.save_training_data:
            return
        training_root = self._training_data_root(shot_idx)
        payload = {
            "schema_version": 3,
            "shot_idx": shot_idx,
            "stage": stage,
            "call_name": call_name,
            "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request": {
                "messages": capture.get("messages", []),
                "input_fields": capture.get("input_fields", {}),
            },
            "raw_response": capture.get("raw_response"),
            "response": capture.get("response"),
            "metadata": metadata or {},
        }
        # Fixed-slot writer may make focused semantic-contract correction
        # calls after receiving valid JSON with invalid slot decisions. Keep
        # that optional trace alongside the final raw/canonical response so a
        # training example does not hide that the final answer was repaired.
        for optional_key in ("raw_response_attempts", "contract_retry_count"):
            if optional_key in capture:
                payload[optional_key] = copy.deepcopy(capture[optional_key])
        payload = self._stabilize_training_media(payload, training_root)
        self._write_json_atomic(
            os.path.join(training_root, stage, f"{call_name}.json"),
            payload,
        )

    @staticmethod
    def _write_text_atomic(path: str, text: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, path)

    def _save_retriever_audit(
        self,
        *,
        shot_idx: int,
        captures: Dict[str, Dict[str, Any]],
        validated_retriever_result: Dict[str, Any],
    ) -> None:
        """Persist every actual retriever call independently of training capture."""
        audit_dir = os.path.join(
            self.working_dir,
            "shots",
            str(shot_idx),
            "memory",
            "retriever_audit",
        )
        for call_name, capture in captures.items():
            messages = copy.deepcopy(capture.get("messages") or [])
            system_prompt = next(
                (
                    str(message.get("content") or "")
                    for message in messages
                    if message.get("role") == "system"
                ),
                "",
            )
            system_filename = f"{call_name}_system_prompt.txt"
            request_filename = f"{call_name}_request.json"
            response_filename = f"{call_name}_response.json"
            system_path = os.path.join(audit_dir, system_filename)
            request_path = os.path.join(audit_dir, request_filename)
            response_path = os.path.join(audit_dir, response_filename)
            self._write_text_atomic(system_path, system_prompt)

            recorded_request = {
                "messages": messages,
                "input_fields": copy.deepcopy(capture.get("input_fields") or {}),
            }
            self._write_json_atomic(request_path, {
                "schema_version": 1,
                "shot_idx": shot_idx,
                "call_name": call_name,
                "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "system_prompt_file": system_filename,
                **recorded_request,
            })
            self._write_json_atomic(response_path, {
                "schema_version": 1,
                "shot_idx": shot_idx,
                "call_name": call_name,
                "raw_response": copy.deepcopy(capture.get("raw_response")),
                "response": copy.deepcopy(capture.get("response")),
                "validated_retriever_result": copy.deepcopy(validated_retriever_result),
            })

    def _write_training_manifest(self, shot_idx: int) -> None:
        if not self.save_training_data:
            return
        root = self._training_data_root(shot_idx)
        files: List[str] = []
        for dirpath, _, filenames in os.walk(root):
            for filename in filenames:
                if filename == "manifest.json" or filename.endswith(".tmp"):
                    continue
                files.append(os.path.relpath(os.path.join(dirpath, filename), root))
        payload = {
            "schema_version": 3,
            "shot_idx": shot_idx,
            "working_dir": self.working_dir,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "stages": ["writer", "verifier", "retriever"],
            "capture_config": {
                "compact_memory_processing": True,
                "structured_state_features": self.enable_structured_state_features,
                "exact_duplicate_guard_enabled": True,
                "full_dictionary_tracking": self.enable_full_dictionary_tracking,
                "interactive_benchmark_generation": self.interactive_benchmark_generation,
            },
            "files": sorted(files),
        }
        self._write_json_atomic(os.path.join(root, "manifest.json"), payload)

    def _write_registry_snapshot(self, shot_mem_dir: str) -> Dict[str, str]:
        snapshot_dir = self._registry_snapshot_dir(shot_mem_dir)
        os.makedirs(snapshot_dir, exist_ok=True)
        paths: Dict[str, str] = {}
        for mem_type in ("character", "environment", "style", "noteworthy"):
            path = self._registry_snapshot_path(shot_mem_dir, mem_type)
            tmp_path = path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(
                    self._registry_snapshot_payload(mem_type),
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            os.replace(tmp_path, path)
            paths[mem_type] = path
        return paths

    def _has_registry_snapshot(self, shot_mem_dir: str) -> bool:
        return all(
            os.path.exists(self._registry_snapshot_path(shot_mem_dir, mem_type))
            for mem_type in ("character", "environment", "style", "noteworthy")
        )

    def _restore_registry_snapshot(self, shot_mem_dir: str) -> bool:
        if not self._has_registry_snapshot(shot_mem_dir):
            return False
        try:
            restored: Dict[str, List[Any]] = {}
            for mem_type in ("character", "environment", "style", "noteworthy"):
                path = self._registry_snapshot_path(shot_mem_dir, mem_type)
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                restored[mem_type] = [
                    _CLS_MAP[mem_type].model_validate(entry)
                    for entry in data.get("entries", [])
                ]
            self.character_memory = restored["character"]
            self.environment_memory = restored["environment"]
            self.style_memory = restored["style"]
            self.noteworthy_memory = restored["noteworthy"]
            self._save_all()
            return True
        except Exception as e:
            logger.warning("Failed to restore registry snapshot from %s: %s", shot_mem_dir, e)
            return False

    def restore_completed_registry_snapshot(self, shot_idx: int) -> bool:
        """Restore the registry state captured after a completed shot."""
        shot_mem_dir = os.path.join(self.working_dir, "shots", str(shot_idx), "memory")
        complete_path = self._memory_complete_path(shot_mem_dir)
        if not os.path.exists(complete_path):
            return False
        restored = self._restore_registry_snapshot(shot_mem_dir)
        if restored:
            logger.info("Restored registry snapshot after shot %d.", shot_idx)
        else:
            logger.warning(
                "Shot %d has memory_complete.json but no usable registry snapshot; "
                "not restoring cached memory state.",
                shot_idx,
            )
        return restored

    def _memory_registries_saved_after(self, timestamp: float) -> bool:
        registry_paths = [
            self._registry_path("character"),
            self._registry_path("environment"),
            self._registry_path("style"),
            self._registry_path("noteworthy"),
        ]
        return all(
            os.path.exists(path) and os.path.getmtime(path) >= timestamp
            for path in registry_paths
        )

    def _write_memory_complete_marker(self, shot_mem_dir: str, shot_idx: int, trace_path: str) -> None:
        marker_path = self._memory_complete_path(shot_mem_dir)
        snapshot_paths = self._write_registry_snapshot(shot_mem_dir)
        payload = {
            "shot_idx": shot_idx,
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "trace_path": trace_path,
            "registries": {
                mem_type: self._registry_path(mem_type)
                for mem_type in ("character", "environment", "style", "noteworthy")
            },
            "registry_snapshot": snapshot_paths,
        }
        tmp_path = marker_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, marker_path)

    def _ensure_legacy_memory_complete_marker(self, shot_mem_dir: str, shot_idx: int, trace_path: str) -> bool:
        """Backfill complete markers for old runs only when registry saves are newer than trace."""
        marker_path = self._memory_complete_path(shot_mem_dir)
        if os.path.exists(marker_path):
            return True
        if not os.path.exists(trace_path):
            return False
        if not self._memory_registries_saved_after(os.path.getmtime(trace_path)):
            return False
        try:
            self._write_memory_complete_marker(shot_mem_dir, shot_idx, trace_path)
            logger.info("Backfilled memory_complete.json for legacy shot %d.", shot_idx)
            return True
        except Exception as e:
            logger.warning("Failed to backfill memory_complete.json for shot %d: %s", shot_idx, e)
            return False

    def _replay_cached_storyboard_sync(
        self,
        shot_mem_dir: str,
        shot_idx: int,
        shot_descriptions: List[ShotBriefDescription],
    ) -> None:
        sync_path = os.path.join(shot_mem_dir, "storyboard_sync.json")
        if not os.path.exists(sync_path):
            return
        try:
            with open(sync_path, "r", encoding="utf-8") as f:
                cached_retriever = json.load(f)
            cached_plan = (cached_retriever or {}).get("next_shot_plan") or {}
            if cached_plan:
                self._apply_next_shot_plan(
                    shot_descriptions,
                    cached_plan,
                    current_shot_idx=shot_idx,
                )
        except Exception as e:
            logger.warning(
                "Shot %d cached storyboard_sync replay failed: %s",
                shot_idx, e,
            )

    # ------------------------------------------------------------------
    # Process shot (main entry point called from pipeline)
    # ------------------------------------------------------------------

    async def process_shot(
        self,
        video_path: str,
        shot_description: ShotDescription,
        shot_descriptions: List[ShotBriefDescription],
        style: str = "",
        characters: Optional[List[CharacterInScene]] = None,
        environments: Optional[List[EnvironmentInScene]] = None,
        causal_context_shot_descriptions: Optional[
            List[ShotBriefDescription]
        ] = None,
        causal_next_shot_visual_desc: Optional[str] = None,
    ) -> MemoryControllerResponse:
        """Run the sampling through retrieval agentic memory pipeline on a freshly rendered shot."""
        return await self._process_shot(
            video_path=video_path,
            shot_description=shot_description,
            shot_descriptions=shot_descriptions,
            style=style,
            characters=characters,
            environments=environments,
            causal_context_shot_descriptions=(
                causal_context_shot_descriptions
            ),
            causal_next_shot_visual_desc=causal_next_shot_visual_desc,
        )

    @record_memory_calls
    async def plan_initial_shot_references(
        self,
        shot_descriptions: List[ShotBriefDescription],
    ) -> Dict:
        """Plan reference fields for shot 0 using the same VLM planner as retriever."""
        if not shot_descriptions:
            return {"next_shot_plan": {}, "applied_updates": []}
        initial_captures: Dict[str, Dict[str, Any]] = {}
        if self.save_training_data:
            self._write_json_atomic(
                os.path.join(
                    self._training_data_root(0),
                    "retriever",
                    "initial_reference_memory_bank_before.json",
                ),
                self._training_memory_payload(shot_idx=0, stage="retriever_initial_reference"),
            )
        result = await self._retriever_plan_next_shot_direct(
            shot_idx=-1,
            shot_descriptions=shot_descriptions,
            executed_actions=[],
            training_captures=initial_captures if self.save_training_data else None,
        )
        plan = (result or {}).get("next_shot_plan") or {}
        applied = self._apply_next_shot_plan(
            shot_descriptions,
            plan,
            current_shot_idx=-1,
        )
        result["applied_updates"] = applied
        for capture_name, capture in initial_captures.items():
            self._save_training_call(
                shot_idx=0,
                stage="retriever",
                call_name=f"initial_reference_{capture_name}",
                capture=capture,
                metadata={"validated_retriever_result": result},
            )
        self._write_training_manifest(0)
        return result


    # ------------------------------------------------------------------
    # Pipeline helpers
    # ------------------------------------------------------------------

    def _build_memory_text(self) -> str:
        """Serialize every entry / every state / every version as tagged lines."""
        lines: List[str] = []
        structured = bool(getattr(self, "enable_structured_state_features", False))
        lines.append("# Character memory")
        for e in self.character_memory:
            lines.append(
                f"- [mem:character:{e.entry_id}] idx={e.character_idx} "
                f"identifier={e.identifier} name={e.name} status={e.status} "
                f"active_state_idx={e.active_state_idx}"
            )
            lines.append(f"    static_features: {e.static_features}")
            for s in e.states:
                lines.append(
                    f"    [mem:character:{e.entry_id}:state{s.state_idx}:v{s.version}] "
                    f"label={s.state_label!r} state_description={s.state_description}"
                )
                if uses_structured_state_features("character", structured):
                    features = normalize_character_state_features(
                        getattr(s, "state_features", {}),
                        full_dictionary_tracking=getattr(
                            self, "enable_full_dictionary_tracking", True,
                        ),
                    )
                    lines.append(f"      state_features={json.dumps(features, ensure_ascii=False)}")
        lines.append("# Environment memory")
        for e in self.environment_memory:
            lines.append(
                f"- [mem:environment:{e.entry_id}] idx={e.environment_idx} "
                f"identifier={e.identifier} name={e.name} status={e.status} "
                f"active_state_idx={e.active_state_idx}"
            )
            lines.append(f"    static_features: {e.static_features}")
            for s in e.states:
                lines.append(
                    f"    [mem:environment:{e.entry_id}:state{s.state_idx}:v{s.version}] "
                    f"label={s.state_label!r} state_description={s.state_description}"
                )
        lines.append("# Style memory")
        for e in self.style_memory:
            lines.append(
                f"- [mem:style:{e.entry_id}] style_label={e.style_label!r} "
                f"palette={e.color_palette!r} "
                f"lighting={e.lighting_convention!r} "
                f"texture={e.texture_style!r} "
                f"v{e.version}"
            )
        lines.append("# Noteworthy memory")
        for e in self.noteworthy_memory:
            placeholder = (
                getattr(e, "planned_future_only", False)
                or not (getattr(e, "states", None) or [])
            )
            lines.append(
                f"- [mem:noteworthy:{e.entry_id}] idx={getattr(e, 'noteworthy_idx', -1)} "
                f"identifier={getattr(e, 'identifier', '') or e.name} "
                f"name={e.name} status={e.status} active_state_idx={getattr(e, 'active_state_idx', 0)} "
                f"category={e.category} "
                f"assoc_character={e.associated_character or ''!r} "
                f"assoc_environment={e.associated_environment or ''!r} "
                f"planned_future_only={placeholder}"
            )
            if e.states:
                for s in e.states:
                    attachment = ""
                    if (
                        self.enable_noteworthy_boundary_controls
                        and (
                            getattr(s, "is_worn", False)
                            or getattr(s, "attached_character", None)
                        )
                    ):
                        attachment = (
                            f" attached_character={getattr(s, 'attached_character', None)!r}"
                            f" is_worn={bool(getattr(s, 'is_worn', False))}"
                            f" mirrors_character_state_idx="
                            f"{getattr(s, 'mirrors_character_state_idx', None)!r}"
                        )
                    if (
                        self.enable_noteworthy_boundary_controls
                        and (
                            getattr(s, "associated_environment", None)
                            or getattr(s, "scope_class", None)
                        )
                    ):
                        attachment += (
                            f" associated_environment={getattr(s, 'associated_environment', None)!r}"
                            f" scope_class={getattr(s, 'scope_class', None)!r}"
                        )
                    lines.append(
                        f"    [mem:noteworthy:{e.entry_id}:state{s.state_idx}:v{s.version}] "
                        f"label={s.state_label!r}{attachment} "
                        f"state_description={s.state_description}"
                    )
            else:
                lines.append(
                    f"    [mem:noteworthy:{e.entry_id}:planned_placeholder] "
                    f"no usable visual state/image yet; "
                    f"first_appearance_shot={getattr(e, 'first_appearance_shot', None)!r}; "
                    f"planning_note={getattr(e, 'planning_note', '') or getattr(e, 'state_description', '')}"
                )
        return "\n".join(lines)

    def _state_maps_to_selections(
        self,
        state_maps: Dict[str, Any],
    ) -> List[Dict[str, int | str]]:
        """Convert legacy storyboard state-map fields to one canonical list."""
        state_maps = state_maps or {}

        def _entry_idx(memory_type: str, entry: Any) -> int:
            attr = {
                "character": "character_idx",
                "environment": "environment_idx",
                "noteworthy": "noteworthy_idx",
            }[memory_type]
            try:
                return int(getattr(entry, attr, -1))
            except (TypeError, ValueError):
                return -1

        catalogs: Dict[str, Dict[int, Any]] = {
            "character": {
                _entry_idx("character", entry): entry
                for entry in self.character_memory
                if getattr(entry, "status", "active") == "active"
                and _entry_idx("character", entry) >= 0
            },
            "environment": {
                _entry_idx("environment", entry): entry
                for entry in self.environment_memory
                if getattr(entry, "status", "active") == "active"
                and _entry_idx("environment", entry) >= 0
            },
            "noteworthy": {
                _entry_idx("noteworthy", entry): entry
                for entry in self.noteworthy_memory
                if getattr(entry, "status", "active") == "active"
                and _entry_idx("noteworthy", entry) >= 0
            },
        }

        def _selected_indices(raw: Any) -> List[int]:
            result: List[int] = []
            for value in raw or []:
                try:
                    idx = int(value)
                except (TypeError, ValueError):
                    continue
                if idx >= 0 and idx not in result:
                    result.append(idx)
            return result

        def _state_idx_for(
            memory_type: str,
            idx: int,
            state_map: Any,
        ) -> Optional[int]:
            if not isinstance(state_map, dict):
                return None
            entry = catalogs[memory_type].get(idx)
            if entry is None:
                return None
            aliases = {
                str(value)
                for value in (
                    getattr(entry, "identifier", ""),
                    getattr(entry, "name", ""),
                    getattr(entry, "entry_id", ""),
                )
                if str(value or "").strip()
            }
            for key, value in state_map.items():
                if str(key) not in aliases:
                    continue
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
            return None

        selected_by_type: Dict[str, List[int]] = {
            "character": _selected_indices(
                state_maps.get("visible_character_idxs")
            ),
            "environment": [],
            "noteworthy": _selected_indices(
                state_maps.get("noteworthy_idxs")
            ),
        }
        try:
            environment_idx = int(state_maps.get("environment_index"))
        except (TypeError, ValueError):
            environment_idx = -1
        if environment_idx >= 0:
            selected_by_type["environment"] = [environment_idx]

        state_maps_by_type = {
            "character": state_maps.get("character_state_map"),
            "environment": (
                state_maps.get("environment_state_map")
                if "environment_state_map" in state_maps
                else state_maps.get("env_state_map")
            ),
            "noteworthy": state_maps.get("noteworthy_state_map"),
        }
        selections: List[Dict[str, int | str]] = []
        for memory_type in ("character", "environment", "noteworthy"):
            for idx in sorted(selected_by_type[memory_type]):
                state_idx = _state_idx_for(
                    memory_type,
                    idx,
                    state_maps_by_type[memory_type],
                )
                if state_idx is None:
                    continue
                selections.append({
                    "type": memory_type,
                    "idx": idx,
                    "state_idx": state_idx,
                })
        return selections

    def _fixed_slot_memory_state(self, memory_type: str, state: Any) -> Dict[str, Any]:
        row = {
            "state_idx": int(getattr(state, "state_idx", 0)),
            "state_description": str(getattr(state, "state_description", "") or ""),
        }
        if uses_structured_state_features(
            memory_type, getattr(self, "enable_structured_state_features", False),
        ):
            row["state_features"] = normalize_character_state_features(
                getattr(state, "state_features", {}),
                full_dictionary_tracking=self.enable_full_dictionary_tracking,
            )
        return row

    def _build_trainable_slim_direct_writer_input(
        self,
        *,
        shot_description: ShotDescription,
        shot_descriptions: List[ShotBriefDescription],
        state_maps: Dict[str, Any],
        causal_next_shot_visual_desc: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build the fixed-slot writer input from the current selections and registry."""

        def _entry_idx(memory_type: str, entry: Any) -> int:
            attr = {
                "character": "character_idx",
                "environment": "environment_idx",
                "noteworthy": "noteworthy_idx",
            }[memory_type]
            try:
                return int(getattr(entry, attr, -1))
            except (TypeError, ValueError):
                return -1

        def _static_description(memory_type: str, entry: Any) -> str:
            if memory_type in {"character", "environment"}:
                return str(getattr(entry, "static_features", "") or "")
            return str(getattr(entry, "description", "") or "")

        def _expanded_entry(memory_type: str, entry: Any) -> Dict[str, Any]:
            states = sorted(
                getattr(entry, "states", None) or [],
                key=lambda state: int(getattr(state, "state_idx", 0)),
            )
            return {
                "type": memory_type,
                "idx": _entry_idx(memory_type, entry),
                "id": str(getattr(entry, "entry_id", "") or ""),
                "name": str(getattr(entry, "name", "") or ""),
                "static_description": _static_description(memory_type, entry),
                "states": [
                    self._fixed_slot_memory_state(memory_type, state) for state in states
                ],
            }

        current_state_selections = self._state_maps_to_selections(state_maps)
        current_entries: List[Tuple[str, Any]] = []
        character_idxs = {
            int(item["idx"])
            for item in current_state_selections
            if item["type"] == "character"
        }
        noteworthy_idxs = {
            int(item["idx"])
            for item in current_state_selections
            if item["type"] == "noteworthy"
        }
        environment_idx = next(
            (
                int(item["idx"])
                for item in current_state_selections
                if item["type"] == "environment"
            ),
            None,
        )

        current_entries.extend(
            ("character", entry)
            for entry in self.character_memory
            if entry.status == "active" and entry.character_idx in character_idxs
        )
        current_entries.extend(
            ("environment", entry)
            for entry in self.environment_memory
            if entry.status == "active" and entry.environment_idx == environment_idx
        )
        current_entries.extend(
            ("noteworthy", entry)
            for entry in self.noteworthy_memory
            if entry.status == "active"
            and getattr(entry, "noteworthy_idx", -1) in noteworthy_idxs
        )
        type_order = {"character": 0, "environment": 1, "noteworthy": 2}
        current_entries.sort(
            key=lambda item: (
                type_order[item[0]],
                _entry_idx(item[0], item[1]),
                str(getattr(item[1], "entry_id", "")),
            )
        )
        expanded_ids = {
            str(getattr(entry, "entry_id", "") or "")
            for _, entry in current_entries
        }

        registry_entries: List[Tuple[str, Any]] = []
        for memory_type, entries in (
            ("character", self.character_memory),
            ("environment", self.environment_memory),
            ("noteworthy", self.noteworthy_memory),
        ):
            registry_entries.extend(
                (memory_type, entry)
                for entry in entries
                if entry.status == "active"
                and str(getattr(entry, "entry_id", "") or "") not in expanded_ids
            )
        registry_entries.sort(
            key=lambda item: (
                type_order[item[0]],
                _entry_idx(item[0], item[1]),
                str(getattr(item[1], "entry_id", "")),
            )
        )

        current_shot_idx = int(getattr(shot_description, "idx", 0))
        current_shot_user_edits = self._interactive_edits_for_shot(
            current_shot_idx
        )
        # In interactive mode only a pipeline-supplied causal preview is safe:
        # it is rewritten using edits active through the CURRENT shot and must
        # exclude edits that arrive immediately before shot N+1.  Without that
        # explicit preview, fail closed rather than exposing the raw next shot.
        next_description = None
        if not self.interactive_benchmark_generation:
            next_description = next(
                (
                    item for item in shot_descriptions or []
                    if self._coerce_state_idx(getattr(item, "idx", None))
                    == current_shot_idx + 1
                ),
                None,
            )
        next_shot = None
        if (
            self.interactive_benchmark_generation
            and causal_next_shot_visual_desc is not None
            and any(
                self._coerce_state_idx(getattr(item, "idx", None))
                == current_shot_idx + 1
                for item in shot_descriptions or []
            )
        ):
            next_shot = {
                "shot_idx": current_shot_idx + 1,
                "visual_description": str(
                    causal_next_shot_visual_desc or ""
                ),
            }
        elif next_description is not None:
            next_shot = {
                "shot_idx": int(getattr(next_description, "idx", current_shot_idx + 1)),
                "visual_description": str(
                    getattr(next_description, "visual_desc", "") or ""
                ),
            }

        current_shot = {
            "shot_idx": current_shot_idx,
            "duration_sec": int(
                getattr(shot_description, "duration_sec", 5) or 5
            ),
            "visual_description": str(
                getattr(shot_description, "visual_desc", "") or ""
            ),
        }
        if self.interactive_benchmark_generation:
            current_shot["user_edits"] = current_shot_user_edits

        return {
            "current_shot": current_shot,
            "next_shot": next_shot,
            "current_state_selections": current_state_selections,
            "current_memory": [
                _expanded_entry(memory_type, entry)
                for memory_type, entry in current_entries
            ],
            "memory_registry": [
                {
                    "type": memory_type,
                    "idx": _entry_idx(memory_type, entry),
                    "id": str(getattr(entry, "entry_id", "") or ""),
                    "name": str(getattr(entry, "name", "") or ""),
                    "static_description": _static_description(memory_type, entry),
                }
                for memory_type, entry in registry_entries
            ],
        }

    def _build_planned_future_noteworthy_text(self, shot_idx: Optional[int] = None) -> str:
        rows: List[Dict[str, Any]] = []
        for e in self.noteworthy_memory:
            if e.status != "active":
                continue
            if not (getattr(e, "planned_future_only", False) or not (getattr(e, "states", None) or [])):
                continue
            first_shot = getattr(e, "first_appearance_shot", None)
            due = None
            try:
                due = shot_idx is not None and first_shot is not None and int(shot_idx) >= int(first_shot)
            except (TypeError, ValueError):
                due = None
            rows.append({
                "entry_id": e.entry_id,
                "idx": getattr(e, "noteworthy_idx", -1),
                "name": e.name,
                "identifier": getattr(e, "identifier", ""),
                "category": e.category,
                "static_features": e.description,
                "narrative_significance": e.narrative_significance,
                "first_appearance_shot": first_shot,
                "planning_note": getattr(e, "planning_note", "") or getattr(e, "state_description", ""),
                "currently_due_or_late": due,
                "usable_state_count": len(getattr(e, "states", None) or []),
            })
        if not rows:
            return ""
        return json.dumps(rows, ensure_ascii=False, indent=2)

    def _build_story_visual_context(
        self,
        shot_descriptions,
        reveal_until_idx: Optional[int] = None,
    ) -> str:
        """Dump only shot indices and visual descriptions for VLM planning."""
        out: List[Dict] = []
        for sd in shot_descriptions or []:
            idx = getattr(sd, "idx", None)
            if reveal_until_idx is not None:
                try:
                    if int(idx) > int(reveal_until_idx):
                        continue
                except (TypeError, ValueError):
                    continue
            row = {
                "idx": idx,
                "visual_desc": getattr(sd, "visual_desc", ""),
            }
            source_clip_indices = list(getattr(sd, "source_clip_indices", []) or [])
            duration_sec = int(getattr(sd, "duration_sec", 5) or 5)
            if len(source_clip_indices) > 1 or duration_sec > 5:
                row.update({
                    "duration_sec": duration_sec,
                    "source_clip_indices": source_clip_indices,
                    "source_time_segments": list(getattr(sd, "source_time_segments", []) or []),
                    "long_shot_reason": getattr(sd, "long_shot_reason", None),
                })
            out.append(row)
        return json.dumps(out, ensure_ascii=False, indent=2)

    def _build_current_story_visual_context(
        self,
        shot_descriptions,
        shot_idx: int,
        *,
        causal_next_shot_available: bool = False,
    ) -> str:
        story = self._build_story_visual_context(
            shot_descriptions,
            reveal_until_idx=(
                shot_idx + 1
                if (
                    self.interactive_benchmark_generation
                    and causal_next_shot_available
                )
                else (
                    shot_idx
                    if self.interactive_benchmark_generation
                    else None
                )
            ),
        )
        return story


    def _build_next_story_visual_context(self, shot_descriptions, shot_idx: int) -> str:
        story = self._build_story_visual_context(
            shot_descriptions,
            reveal_until_idx=shot_idx + 1 if self.interactive_benchmark_generation else None,
        )
        return story

    @staticmethod
    def _is_long_shot_description(shot_description) -> bool:
        source_clip_indices = list(getattr(shot_description, "source_clip_indices", []) or [])
        duration_sec = int(getattr(shot_description, "duration_sec", 5) or 5)
        return len(source_clip_indices) > 1 or duration_sec > 5

    def _build_current_shot_state_maps(self, sd: ShotDescription) -> Dict:
        """Return first-frame-only state maps for the current shot."""
        def _g(name: str):
            return getattr(sd, name, None) or {}
        char = _g("character_state_map")
        env = _g("env_state_map")
        note = _g("noteworthy_state_map")
        return {
            "visible_character_idxs": list(getattr(sd, "visible_character_idxs", []) or []),
            "character_state_map": char,
            "environment_index": getattr(sd, "env_idx", None),
            "env_state_map": env,
            "noteworthy_idxs": list(getattr(sd, "noteworthy_idxs", []) or []),
            "noteworthy_state_map": note,
        }

    def build_planned_memory_state_context(self, shot_description) -> Dict[str, Any]:
        """Return the planned first-frame memory states for decomposition.

        The returned object is intentionally text-first and deterministic. It is
        used both as decomposer input and as part of the shot-description cache
        signature, so it includes state_idx and version alongside the human
        readable state text.
        """
        plan = self._build_current_shot_state_maps(shot_description)
        context: Dict[str, Any] = {
            "planning_fields": plan,
            "character_states": [],
            "environment_states": [],
            "noteworthy_states": [],
        }

        def _map_lookup(mapping: Dict[str, int], entry: Any) -> Optional[int]:
            for key in self._retriever_key_aliases(entry):
                if key in mapping:
                    try:
                        return int(mapping[key])
                    except (TypeError, ValueError):
                        return None
            return None

        char_idxs = {
            int(i) for i in plan.get("visible_character_idxs", [])
            if isinstance(i, int) or (isinstance(i, str) and str(i).isdigit())
        }
        char_map = plan.get("character_state_map") or {}
        for entry in self.character_memory:
            if entry.status != "active" or entry.character_idx not in char_idxs:
                continue
            state_idx = _map_lookup(char_map, entry)
            if state_idx is None:
                state_idx = self._retriever_safe_active_state_idx(entry)
            state = next((s for s in entry.states if s.state_idx == state_idx), None)
            context["character_states"].append({
                "idx": entry.character_idx,
                "entry_id": entry.entry_id,
                "identifier": entry.identifier,
                "name": entry.name,
                "static_features": entry.static_features,
                "state_idx": state_idx,
                "state_label": getattr(state, "state_label", "") if state else "",
                "version": getattr(state, "version", 0) if state else 0,
                "state_description": getattr(state, "state_description", entry.state_description) if state else entry.state_description,
                "state_features": (
                    normalize_character_state_features(
                        getattr(state, "state_features", {}),
                        full_dictionary_tracking=getattr(
                            self, "enable_full_dictionary_tracking", True,
                        ),
                    )
                    if state and uses_structured_state_features(
                        "character",
                        getattr(self, "enable_structured_state_features", False),
                    ) else
                    (getattr(state, "state_features", {}) if state else {})
                ),
            })

        try:
            env_idx = int(plan.get("environment_index"))
        except (TypeError, ValueError):
            env_idx = None
        env_map = plan.get("env_state_map") or {}
        for entry in self.environment_memory:
            if entry.status != "active" or entry.environment_idx != env_idx:
                continue
            state_idx = _map_lookup(env_map, entry)
            if state_idx is None:
                state_idx = self._retriever_safe_active_state_idx(entry)
            state = next((s for s in entry.states if s.state_idx == state_idx), None)
            context["environment_states"].append({
                "idx": entry.environment_idx,
                "entry_id": entry.entry_id,
                "identifier": entry.identifier,
                "name": entry.name,
                "static_features": entry.static_features,
                "state_idx": state_idx,
                "state_label": getattr(state, "state_label", "") if state else "",
                "version": getattr(state, "version", 0) if state else 0,
                "state_description": getattr(state, "state_description", entry.state_description) if state else entry.state_description,
                "state_features": {},
            })

        note_idxs = {
            int(i) for i in plan.get("noteworthy_idxs", [])
            if isinstance(i, int) or (isinstance(i, str) and str(i).isdigit())
        }
        note_map = plan.get("noteworthy_state_map") or {}
        for entry in self.noteworthy_memory:
            if entry.status != "active" or getattr(entry, "noteworthy_idx", -1) not in note_idxs:
                continue
            state_idx = _map_lookup(note_map, entry)
            if state_idx is None:
                state_idx = self._retriever_safe_active_state_idx(entry)
            state = next((s for s in entry.states if s.state_idx == state_idx), None)
            context["noteworthy_states"].append({
                "idx": getattr(entry, "noteworthy_idx", -1),
                "entry_id": entry.entry_id,
                "identifier": getattr(entry, "identifier", ""),
                "name": entry.name,
                "category": entry.category,
                "associated_character": entry.associated_character,
                "associated_environment": entry.associated_environment,
                "state_idx": state_idx,
                "state_label": getattr(state, "state_label", "") if state else "",
                "version": getattr(state, "version", 0) if state else 0,
                "state_description": getattr(state, "state_description", entry.state_description) if state else entry.state_description,
                "state_features": {},
                "state_associated_environment": getattr(state, "associated_environment", None) if state else None,
                "scope_class": getattr(state, "scope_class", None) if state else None,
            })

        lines: List[str] = []
        lines.append(json.dumps(context["planning_fields"], ensure_ascii=False, indent=2))
        if context["character_states"]:
            lines.append("# Selected character states")
            for item in context["character_states"]:
                lines.append(
                    f"- idx={item['idx']} identifier={item['identifier']} "
                    f"state_{item['state_idx']} v{item['version']} "
                    f"static={item['static_features']} state={item['state_description']}"
                )
                if uses_structured_state_features(
                    "character",
                    getattr(self, "enable_structured_state_features", False),
                ) and item.get("state_features"):
                    lines.append(f"  features={json.dumps(item['state_features'], ensure_ascii=False)}")
        if context["environment_states"]:
            lines.append("# Selected environment states")
            for item in context["environment_states"]:
                lines.append(
                    f"- idx={item['idx']} identifier={item['identifier']} "
                    f"state_{item['state_idx']} v{item['version']} "
                    f"static={item['static_features']} state={item['state_description']}"
                )
        if context["noteworthy_states"]:
            lines.append("# Selected noteworthy states")
            for item in context["noteworthy_states"]:
                lines.append(
                    f"- idx={item['idx']} identifier={item['identifier'] or item['name']} "
                    f"state_{item['state_idx']} v{item['version']} "
                    + (
                        f"assoc_env={item.get('state_associated_environment') or item.get('associated_environment') or ''} "
                        f"scope={item.get('scope_class') or ''} "
                        if self.enable_noteworthy_boundary_controls else ""
                    )
                    + f"state={item['state_description']}"
                )
        context["text"] = "\n".join(lines)
        return context

    def _ref_images_for_verify(
        self, target_memory_type: str, target_id: Optional[str], target_state_idx: Optional[int],
    ) -> List[Tuple[str, str]]:
        """verifier: provide the target state (all versions) + other states' latest."""
        if not target_id:
            return []
        out: List[Tuple[str, str]] = []
        if target_memory_type == "character":
            entry = next((x for x in self.character_memory if x.entry_id == target_id), None)
            if not entry:
                return []
            for s in entry.states:
                for role in ("front", "side", "back"):
                    p = (s.portrait_paths or {}).get(role)
                    if not p or not os.path.exists(p):
                        continue
                    is_target = (target_state_idx is not None and s.state_idx == target_state_idx)
                    tag = (f"[target:state{s.state_idx}:v{s.version}:{role}]"
                           if is_target else f"[other:state{s.state_idx}:v{s.version}:{role}]")
                    out.append((p, tag))
                    break
        elif target_memory_type == "environment":
            entry = next((x for x in self.environment_memory if x.entry_id == target_id), None)
            if not entry:
                return []
            for s in entry.states:
                if s.image_path and os.path.exists(s.image_path):
                    is_target = (target_state_idx is not None and s.state_idx == target_state_idx)
                    tag = (f"[target:state{s.state_idx}:v{s.version}]"
                           if is_target else f"[other:state{s.state_idx}:v{s.version}]")
                    out.append((s.image_path, tag))
        elif target_memory_type == "noteworthy":
            entry = next((x for x in self.noteworthy_memory if x.entry_id == target_id), None)
            if not entry:
                return []
            for s in entry.states or []:
                if s.image_path and os.path.exists(s.image_path):
                    is_target = (target_state_idx is not None and s.state_idx == target_state_idx)
                    tag = (f"[target:state{s.state_idx}:v{s.version}]"
                           if is_target else f"[other:state{s.state_idx}:v{s.version}]")
                    out.append((s.image_path, tag))
        return out[:12]

    def _memory_store_for_type(self, memory_type: str) -> List[Any]:
        if memory_type == "character":
            return list(self.character_memory)
        if memory_type == "environment":
            return list(self.environment_memory)
        if memory_type == "noteworthy":
            return list(self.noteworthy_memory)
        if memory_type == "style":
            return list(self.style_memory)
        return []

    def _find_exact_state_description_duplicate(
        self,
        *,
        memory_type: Any,
        target_id: Any = None,
        target_name: Any = None,
        state_description: Any,
        state_features: Optional[Dict] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return the matching stored state when text is exactly duplicated.

        Equality is case- and punctuation-sensitive after collapsing layout
        whitespace. Only states belonging to the same resolved memory entry
        are compared; two distinct entities may legitimately share a visual
        description.
        """
        normalized_type = _normalize_memory_type(memory_type)
        normalized_text = _normalize_exact_state_text(state_description)
        if normalized_type is None or not normalized_text:
            return None
        raw_target = target_id if target_id not in (None, "") else target_name
        entry, status = self._resolve_memory_target(
            normalized_type,
            raw_target,
        )
        if status != "resolved" or entry is None:
            return None
        for state in getattr(entry, "states", []) or []:
            stored_text = getattr(state, "state_description", "")
            if _normalize_exact_state_text(stored_text) != normalized_text:
                continue
            if state_features is not None:
                stored = self._fixed_slot_memory_state(normalized_type, state)
                if stored.get("state_features") != state_features:
                    continue
            return {
                "match_scope": "registry",
                "memory_type": normalized_type,
                "target_id": getattr(entry, "entry_id", None),
                "matched_state_idx": getattr(state, "state_idx", None),
                "matched_state_description": stored_text,
                "candidate_state_description": str(state_description or ""),
            }
        return None


    def _writer_duplicate_comparison(self) -> str:
        comparison = "whitespace-normalized_case-sensitive_exact_text"
        if getattr(self, "enable_structured_state_features", False):
            comparison += "_and_character_state_features"
        return comparison

    def _write_writer_duplicate_stats(
        self,
        *,
        shot_mem_dir: str,
        shot_idx: int,
        stats: Dict[str, Any],
    ) -> None:
        """Persist per-shot stats and rebuild a resumable run aggregate."""
        payload = copy.deepcopy(stats)
        payload["schema_version"] = 1
        payload["shot_idx"] = shot_idx
        generated = int(payload.get("generated_state_count") or 0)
        duplicates = int(payload.get("exact_duplicate_state_count") or 0)
        payload["exact_duplicate_rate"] = (
            duplicates / generated if generated else 0.0
        )
        per_shot_path = os.path.join(
            shot_mem_dir,
            "writer_duplicate_stats.json",
        )
        self._write_json_atomic(per_shot_path, payload)

        rows: List[Dict[str, Any]] = []
        shots_root = os.path.join(self.working_dir, "shots")
        if os.path.isdir(shots_root):
            for shot_name in os.listdir(shots_root):
                try:
                    aggregate_shot_idx = int(shot_name)
                except (TypeError, ValueError):
                    continue
                path = os.path.join(
                    shots_root,
                    shot_name,
                    "memory",
                    "writer_duplicate_stats.json",
                )
                if not os.path.exists(path):
                    # Earlier runs stored per-shot statistics under a numbered filename.
                    path = os.path.join(os.path.dirname(path), f"{numbered_name('writer')}_duplicate_stats.json")
                    if not os.path.exists(path):
                        continue
                try:
                    with open(path, "r", encoding="utf-8") as handle:
                        row = role_fields(json.load(handle))
                except Exception as exc:
                    logger.warning(
                        "Could not aggregate writer duplicate stats from %s: %s",
                        path,
                        exc,
                    )
                    continue
                rows.append({
                    "shot_idx": aggregate_shot_idx,
                    "generated_state_count": int(
                        row.get("generated_state_count") or 0
                    ),
                    "exact_duplicate_state_count": int(
                        row.get("exact_duplicate_state_count") or 0
                    ),
                    "post_verifier_exact_duplicate_state_count": int(
                        row.get("post_verifier_exact_duplicate_state_count") or 0
                    ),
                    "blocked_exact_duplicate_state_count": int(
                        row.get("blocked_exact_duplicate_state_count") or 0
                    ),
                    "path": os.path.relpath(path, self.working_dir),
                })
        rows.sort(key=lambda row: row["shot_idx"])
        total_generated = sum(row["generated_state_count"] for row in rows)
        total_duplicates = sum(
            row["exact_duplicate_state_count"] for row in rows
        )
        aggregate = {
            "schema_version": 1,
            "comparison": self._writer_duplicate_comparison(),
            "processed_shot_count": len(rows),
            "generated_state_count": total_generated,
            "exact_duplicate_state_count": total_duplicates,
            "exact_duplicate_rate": (
                total_duplicates / total_generated
                if total_generated
                else 0.0
            ),
            "post_verifier_exact_duplicate_state_count": sum(
                row["post_verifier_exact_duplicate_state_count"] for row in rows
            ),
            "blocked_exact_duplicate_state_count": sum(
                row["blocked_exact_duplicate_state_count"] for row in rows
            ),
            "shots": rows,
        }
        self._write_json_atomic(
            os.path.join(self.working_dir, "writer_duplicate_stats.json"),
            aggregate,
        )

    def _resolve_memory_target(
        self, memory_type: str, raw_target: Any,
    ) -> Tuple[Optional[Any], str]:
        """Resolve a raw id/name/identifier to one active memory entry.

        Returns ``(entry, status)`` where status is one of resolved, missing,
        ambiguous, or empty.
        """
        if raw_target is None or raw_target == "":
            return None, "empty"
        store = [
            e for e in self._memory_store_for_type(memory_type)
            if getattr(e, "status", "active") == "active"
        ]
        raw = str(raw_target).strip()
        exact = [e for e in store if getattr(e, "entry_id", None) == raw]
        if len(exact) == 1:
            return exact[0], "resolved"
        if len(exact) > 1:
            return None, "ambiguous"

        # Prompt headers may be copied as IDs, with or without their brackets.
        # Unwrap only a matching type; never resolve a foreign-type wrapper by name.
        wrapped = raw[1:-1].strip() if raw.startswith("[") and raw.endswith("]") else raw
        if wrapped.startswith("mem:"):
            parts = wrapped.split(":", 2)
            if len(parts) != 3 or parts[1] != memory_type:
                return None, "missing"
            raw = parts[2].strip()
            exact = [e for e in store if getattr(e, "entry_id", None) == raw]
            if len(exact) == 1:
                return exact[0], "resolved"
            if len(exact) > 1:
                return None, "ambiguous"

        key = _memory_alias_key(raw)
        if not key:
            return None, "empty"

        id_matches = [e for e in store if _memory_alias_key(getattr(e, "entry_id", "")) == key]
        if len(id_matches) == 1:
            return id_matches[0], "resolved"
        if len(id_matches) > 1:
            return None, "ambiguous"

        alias_matches = []
        for entry in store:
            aliases = [
                getattr(entry, "identifier", ""),
                getattr(entry, "name", ""),
                getattr(entry, "style_label", ""),
            ]
            for alias in aliases:
                if alias and _memory_alias_key(alias) == key:
                    alias_matches.append(entry)
                    break
        unique = {getattr(e, "entry_id", ""): e for e in alias_matches}
        if len(unique) == 1:
            return next(iter(unique.values())), "resolved"
        if len(unique) > 1:
            return None, "ambiguous"
        return None, "missing"

    @staticmethod
    def _coerce_state_idx(raw: Any) -> Optional[int]:
        if raw is None or raw == "":
            return None
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _state_exists(entry: Any, state_idx: Optional[int]) -> bool:
        if state_idx is None:
            return False
        return any(getattr(s, "state_idx", None) == state_idx for s in getattr(entry, "states", []) or [])

    def _resolve_direct_write_base_state_idx(
        self,
        *,
        memory_type: str,
        entry: Any,
        state_maps: Dict[str, Any],
    ) -> Tuple[Optional[int], str]:
        """Resolve an UPDATE base only from this shot's first-frame plan."""
        idx_attr = {
            "character": "character_idx",
            "environment": "environment_idx",
            "noteworthy": "noteworthy_idx",
        }.get(memory_type)
        if idx_attr is None:
            return None, f"unsupported memory type {memory_type!r}"
        entry_idx = self._coerce_state_idx(getattr(entry, idx_attr, None))
        matching_selections = [
            selection
            for selection in self._state_maps_to_selections(state_maps)
            if selection["type"] == memory_type
            and int(selection["idx"]) == entry_idx
        ]
        if entry_idx is None or not matching_selections:
            return None, (
                f"{memory_type} target {getattr(entry, 'entry_id', '')!r} is not "
                "selected by the current shot's first-frame state selections"
            )

        if memory_type == "noteworthy" and self._is_noteworthy_placeholder(entry):
            return None, "materialize noteworthy placeholder without an existing base"

        unique_values = sorted({
            int(selection["state_idx"])
            for selection in matching_selections
        })
        if len(unique_values) != 1:
            return None, (
                f"ambiguous first-frame state selections {unique_values} for "
                f"{getattr(entry, 'entry_id', '')!r}"
            )
        base_state_idx = unique_values[0]
        if not self._state_exists(entry, base_state_idx):
            return None, (
                f"first-frame base state {base_state_idx} does not exist on "
                f"{getattr(entry, 'entry_id', '')!r}"
            )
        return base_state_idx, "resolved from current first-frame state selections"

    def _normalize_trainable_slim_direct_write(
        self,
        *,
        write: Any,
        state_maps: Dict[str, Any],
        duration_sec: int,
    ) -> Tuple[Optional[Dict[str, Any]], str]:
        """Validate one model write and build its handler-compatible action."""
        if not isinstance(write, dict):
            return None, "write must be a JSON object"
        memory_type = str(write.get("type") or "").strip().lower()
        structured = uses_structured_state_features(
            memory_type, getattr(self, "enable_structured_state_features", False),
        )
        forbidden = {
            "target_state_idx",
            "base_state_idx",
            "state_idx",
            "state_features",
        }
        if not structured:
            forbidden.add("proposed_state_features")
        if not structured or self.enable_full_dictionary_tracking:
            forbidden.add("removed_state_feature_keys")
        present_forbidden = sorted(forbidden.intersection(write))
        if present_forbidden:
            return None, (
                "model must not output state indices/features: "
                + ", ".join(present_forbidden)
            )

        op = str(write.get("op") or "").strip().lower()
        if op not in {"add", "update"}:
            return None, f"unsupported op {op!r}; allowed ops are add and update"
        if memory_type not in {"character", "environment", "noteworthy"}:
            return None, f"unsupported type {memory_type!r}"
        state_description = " ".join(
            str(write.get("state_description") or "").split()
        )
        if not state_description:
            return None, f"{op} requires state_description"

        raw_seconds = write.get("evidence_seconds")
        if not isinstance(raw_seconds, list) or not raw_seconds:
            return None, f"{op} requires a non-empty evidence_seconds list"
        evidence_seconds: List[int] = []
        for raw_second in raw_seconds:
            second = self._coerce_state_idx(raw_second)
            if second is None or second < 0 or second >= max(int(duration_sec), 1):
                return None, (
                    f"invalid evidence second {raw_second!r} for duration "
                    f"{duration_sec}"
                )
            if second not in evidence_seconds:
                evidence_seconds.append(second)
        evidence_seconds.sort()

        normalized_write: Dict[str, Any] = {
            "op": op,
            "type": memory_type,
            "state_description": state_description,
            "evidence_seconds": evidence_seconds,
        }
        final_action: Dict[str, Any] = {
            "action_type": op.upper(),
            "memory_type": memory_type,
            "proposed_text": state_description,
        }

        if structured:
            features = write.get("proposed_state_features")
            if not isinstance(features, dict):
                return None, "character write requires a proposed_state_features object"
            normalized_write["proposed_state_features"] = normalize_character_state_features(
                features, full_dictionary_tracking=self.enable_full_dictionary_tracking,
            )
            if "removed_state_feature_keys" in write:
                removed = write["removed_state_feature_keys"]
                if (op != "update" or not isinstance(removed, list)
                        or not all(isinstance(key, str) for key in removed)):
                    return None, "removed_state_feature_keys requires a character update and a list of keys"
                normalized_write["removed_state_feature_keys"] = [
                    key for key in dict.fromkeys(removed)
                    if key in normalize_dynamic_state_features({key: None})
                ]
                final_action["removed_state_feature_keys"] = normalized_write["removed_state_feature_keys"]
            final_action["proposed_state_features"] = normalized_write["proposed_state_features"]

        if op == "add":
            raw_id = write.get("id")
            if raw_id is not None and raw_id != "":
                return None, "add must omit id"
            name = " ".join(str(write.get("name") or "").split())
            if not name:
                return None, "add requires name"
            existing, status = self._resolve_memory_target(memory_type, name)
            if status in {"resolved", "ambiguous"}:
                return None, (
                    f"add name {name!r} matches existing memory; use update"
                )
            normalized_write["name"] = name
            final_action.update({"target_id": None, "target_name": name})
            return {
                "write": normalized_write,
                "final_action": final_action,
            }, "ok"

        target_id = str(write.get("id") or "").strip()
        if not target_id:
            return None, "update requires exact id"
        entry, status = self._resolve_memory_target(memory_type, target_id)
        if status != "resolved" or entry is None:
            return None, f"update target {target_id!r} is {status}"
        exact_id = str(getattr(entry, "entry_id", "") or "")
        if target_id != exact_id:
            return None, (
                f"update id must be exact entry id {exact_id!r}, got {target_id!r}"
            )
        base_state_idx, base_note = self._resolve_direct_write_base_state_idx(
            memory_type=memory_type,
            entry=entry,
            state_maps=state_maps,
        )
        if base_state_idx is None and not self._is_noteworthy_placeholder(entry):
            return None, base_note
        normalized_write["id"] = exact_id
        final_action.update({
            "target_id": exact_id,
            "target_name": None,
            "target_state_idx": base_state_idx,
        })
        result = {"write": normalized_write, "final_action": final_action}
        if structured:
            base = next(state for state in entry.states if state.state_idx == base_state_idx)
            result["base_state_features"] = self._fixed_slot_memory_state(memory_type, base)["state_features"]
        return result, base_note

    def _validate_writer_writes(
        self,
        *,
        raw_writes: List[Any],
        state_maps: Dict[str, Any],
        duration_sec: int,
    ) -> Dict[str, Any]:
        """Resolve writer targets and reject invalid or duplicate state changes."""
        validated: List[Dict[str, Any]] = []
        resolutions: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        work_items: List[Dict[str, Any]] = []
        seen_targets: Set[Tuple[str, str]] = set()
        seen_states: Dict[Tuple[str, str, str, str], int] = {}
        duplicate_records: List[Dict[str, Any]] = []

        for raw_index, raw_write in enumerate(raw_writes):
            normalized, validation_note = (
                self._normalize_trainable_slim_direct_write(
                    write=raw_write,
                    state_maps=state_maps,
                    duration_sec=duration_sec,
                )
            )
            if normalized is None:
                rejected.append({
                    "index": raw_index,
                    "phase": "validation",
                    "reason": validation_note,
                    "write": copy.deepcopy(raw_write),
                })
                continue

            clean_write = normalized["write"]
            final_action = normalized["final_action"]
            if "proposed_state_features" in final_action:
                # Merge the proposed features with the selected base state.
                final_action, feature_note = self._normalize_verifier_final_action({}, final_action)
                if final_action is None:
                    rejected.append({
                        "index": raw_index, "phase": "validation",
                        "reason": feature_note, "write": clean_write,
                    })
                    continue
            target_key = (
                clean_write["type"],
                str(
                    clean_write.get("id")
                    or clean_write.get("name")
                    or ""
                ).lower(),
            )
            normalized_text = _normalize_exact_state_text(
                clean_write.get("state_description")
            )
            features = final_action.get("proposed_state_features")
            feature_key = json.dumps(features, sort_keys=True) if features is not None else ""
            state_key = (*target_key, normalized_text, feature_key)
            duplicate = self._find_exact_state_description_duplicate(
                memory_type=clean_write["type"],
                target_id=clean_write.get("id"),
                target_name=clean_write.get("name"),
                state_description=clean_write.get("state_description"),
                state_features=features,
            )
            if duplicate is None and state_key in seen_states:
                duplicate = {
                    "match_scope": "writer_output",
                    "memory_type": clean_write["type"],
                    "target_id": clean_write.get("id"),
                    "target_name": clean_write.get("name"),
                    "matched_source_index": seen_states[state_key],
                    "matched_state_description": clean_write.get(
                        "state_description"
                    ),
                    "candidate_state_description": clean_write.get(
                        "state_description"
                    ),
                }
            if duplicate is not None:
                record = {
                    "source_index": raw_index,
                    "phase": "writer_pre_verification",
                    "blocked": True,
                    **duplicate,
                }
                duplicate_records.append(record)
                rejected.append({
                    "index": raw_index,
                    "phase": "writer_exact_duplicate_guard",
                    "reason": (
                        "exact duplicate state_description blocked before "
                        "verifier"
                    ),
                    "write": copy.deepcopy(raw_write),
                    "duplicate_match": copy.deepcopy(record),
                })
                continue
            if final_action["action_type"] == "NONE":
                rejected.append({
                    "index": raw_index, "phase": "validation",
                    "reason": feature_note, "write": clean_write,
                })
                continue
            if target_key in seen_targets:
                rejected.append({
                    "index": raw_index,
                    "phase": "validation",
                    "reason": "duplicate write for the same type and target",
                    "write": copy.deepcopy(raw_write),
                })
                continue
            seen_targets.add(target_key)
            seen_states[state_key] = raw_index

            resolution = {
                "index": raw_index,
                "op": clean_write["op"],
                "type": clean_write["type"],
                "target": clean_write.get("id") or clean_write.get("name"),
                "base_state_idx": final_action.get("target_state_idx"),
                "base_source": (
                    "current_first_frame_state_selections"
                    if clean_write["op"] == "update"
                    else None
                ),
                "note": validation_note,
            }
            if "base_state_features" in normalized:
                resolution["base_state_features"] = normalized["base_state_features"]
            validated.append(copy.deepcopy(clean_write))
            resolutions.append(resolution)
            work_items.append({
                "index": raw_index,
                "write": clean_write,
                "final_action": final_action,
                "resolution": resolution,
            })

        type_order = {"character": 0, "environment": 1, "noteworthy": 2}
        work_items.sort(key=lambda item: (
            type_order.get(item["write"]["type"], 3),
            item["index"],
        ))

        duplicate_count = len(duplicate_records)
        duplicate_stats = {
            "schema_version": 1,
            "comparison": self._writer_duplicate_comparison(),
            "exact_duplicate_guard_enabled": True,
            "generated_state_count": len(raw_writes),
            "exact_duplicate_state_count": duplicate_count,
            "exact_duplicate_rate": (
                duplicate_count / len(raw_writes) if raw_writes else 0.0
            ),
            "post_verifier_exact_duplicate_state_count": 0,
            "blocked_exact_duplicate_state_count": duplicate_count,
            "duplicate_records": duplicate_records,
        }
        return {
            "validated_writes": validated,
            "controller_resolutions": resolutions,
            "rejected_writes": rejected,
            "work_items": work_items,
            "duplicate_stats": duplicate_stats,
        }

    @staticmethod
    def _writer_verification_proposals(work_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        verification_proposals = []
        for item in work_items:
            write = item["write"]
            final_action = item["final_action"]
            proposal = {
                "id": f"w{item['index']}",
                "proposal_type": f"PROPOSE_{write['op'].upper()}",
                "memory_type": write["type"],
                "target_id": final_action.get("target_id"),
                "target_name": final_action.get("target_name"),
                "target_state_idx": final_action.get("target_state_idx"),
                "proposed_text": final_action.get("proposed_text"),
                "supporting_seconds": list(write["evidence_seconds"]),
                "reasoning": "Controller-validated direct write awaiting verification.",
            }
            if "proposed_state_features" in write:
                proposal["proposed_state_features"] = write["proposed_state_features"]
                if "removed_state_feature_keys" in write:
                    proposal["removed_state_feature_keys"] = write["removed_state_feature_keys"]
                if "base_state_features" in item["resolution"]:
                    proposal["base_state_features"] = item["resolution"]["base_state_features"]
            verification_proposals.append(proposal)
        return verification_proposals

    @staticmethod
    def _is_noteworthy_placeholder(entry: Any) -> bool:
        if getattr(entry, "memory_type", "") != "noteworthy":
            return False
        if getattr(entry, "states", None):
            return False
        return (
            bool(getattr(entry, "planned_future_only", False))
            or not bool(getattr(entry, "initial_state_is_available", True))
        )

    @staticmethod
    def _has_noteworthy_placeholder_state0(entry: Any) -> bool:
        if getattr(entry, "memory_type", "") != "noteworthy":
            return False
        state0 = next(
            (s for s in getattr(entry, "states", []) or [] if getattr(s, "state_idx", None) == 0),
            None,
        )
        if state0 is None:
            return False
        text = " ".join(
            str(v or "")
            for v in (
                getattr(state0, "state_description", ""),
                getattr(state0, "state_label", ""),
                getattr(entry, "state_description", ""),
                getattr(entry, "description", ""),
                getattr(entry, "planning_note", ""),
            )
        ).lower()
        placeholder_markers = (
            "not yet applied",
            "not yet visible",
            "not yet introduced",
            "introduced when",
            "first appears",
            "first appear",
            "first visible",
            "not yet present",
        )
        return any(marker in text for marker in placeholder_markers)

    def _normalize_verifier_final_action(
        self, proposal: Dict, final_action: Dict,
    ) -> Tuple[Optional[Dict], str]:
        """Repair/validate a verifier final_action before handler execution."""
        fa = dict(final_action or {})

        raw_action = (
            fa.get("action_type")
            or fa.get("action")
            or fa.get("proposal_type")
            or proposal.get("action_type")
            or proposal.get("action")
            or proposal.get("proposal_type")
            or "NONE"
        )
        action_type = str(raw_action or "NONE").upper()
        if action_type.startswith("PROPOSE_"):
            action_type = action_type[len("PROPOSE_"):]
        if action_type not in {"ADD", "UPDATE", "DELETE", "NONE"}:
            return None, f"invalid final_action action_type {raw_action!r}"
        fa["action_type"] = action_type

        memory_type = None
        for raw_memory_type in (
            fa.get("memory_type"),
            fa.get("target_type"),
            proposal.get("memory_type"),
            proposal.get("target_type"),
        ):
            memory_type = _normalize_memory_type(raw_memory_type)
            if memory_type:
                break
        if not memory_type:
            return None, "invalid final_action memory_type"
        fa["memory_type"] = memory_type
        structured = uses_structured_state_features(
            memory_type,
            getattr(self, "enable_structured_state_features", False),
        )
        full_dictionary_tracking = getattr(
            self, "enable_full_dictionary_tracking", True,
        )
        if not structured:
            fa.pop("proposed_state_features", None)
            fa.pop("removed_state_feature_keys", None)
        state_feature_note = ""
        if (
            structured
            and action_type in {"ADD", "UPDATE"}
            and memory_type == "character"
        ):
            raw_features = fa.get("proposed_state_features")
            if not isinstance(raw_features, dict):
                raw_features = proposal.get("proposed_state_features")
            if not isinstance(raw_features, dict):
                fa["action_type"] = "NONE"
                fa["proposed_text"] = None
                fa.pop("proposed_state_features", None)
                return fa, (
                    "structured-state-guard: missing proposed_state_features; "
                    "downgraded to NONE"
                )
            if full_dictionary_tracking:
                fa.pop("removed_state_feature_keys", None)
                completed_features = complete_state_features(memory_type, raw_features)
                filled_null_keys = [
                    key for key, value in completed_features.items()
                    if key not in raw_features and value is None
                ]
                fa["proposed_state_features"] = completed_features
                fa["state_feature_validation"] = {
                    "memory_type": memory_type,
                    "filled_null_keys": filled_null_keys,
                }
                if filled_null_keys:
                    state_feature_note = (
                        "structured-state-guard: completed missing keys with null"
                    )
            else:
                normalized_features = normalize_dynamic_state_features(raw_features)
                removed_invalid_keys = [
                    str(key) for key in raw_features
                    if key not in normalized_features
                ]
                fa["proposed_state_features"] = normalized_features
                raw_removed_keys = fa.get("removed_state_feature_keys")
                if not isinstance(raw_removed_keys, list):
                    raw_removed_keys = proposal.get("removed_state_feature_keys")
                valid_removed_keys = [
                    key for key in (raw_removed_keys or [])
                    if isinstance(key, str)
                    and key in normalize_dynamic_state_features({key: None})
                ]
                if valid_removed_keys:
                    fa["removed_state_feature_keys"] = list(dict.fromkeys(valid_removed_keys))
                else:
                    fa.pop("removed_state_feature_keys", None)
                fa["state_feature_validation"] = {
                    "memory_type": memory_type,
                    "mode": "dynamic",
                    "removed_invalid_keys": removed_invalid_keys,
                }

        if action_type in {"UPDATE", "DELETE"}:
            candidates = [
                fa.get("target_id"),
                fa.get("identifier"),
                fa.get("id"),
                fa.get("target_name"),
                proposal.get("target_id"),
                proposal.get("identifier"),
                proposal.get("id"),
                proposal.get("target_name"),
            ]
            resolved_entry = None
            seen_candidates: Set[str] = set()
            failures: List[str] = []
            for candidate in candidates:
                if candidate is None or candidate == "":
                    continue
                key = str(candidate)
                if key in seen_candidates:
                    continue
                seen_candidates.add(key)
                entry, status = self._resolve_memory_target(memory_type, candidate)
                if status == "resolved":
                    resolved_entry = entry
                    break
                if status in {"missing", "ambiguous"}:
                    failures.append(f"{candidate!r}:{status}")
            if resolved_entry is None:
                detail = ", ".join(failures) or "no target candidate"
                return None, f"{action_type} target_id unresolved for {memory_type}: {detail}"
            fa["target_id"] = getattr(resolved_entry, "entry_id", None)

            if action_type == "UPDATE" and memory_type in {"character", "environment", "noteworthy"}:
                raw_state = (
                    fa.get("target_state_idx")
                    if fa.get("target_state_idx") is not None
                    else fa.get("state_idx", fa.get("base_state_idx"))
                )
                target_state_idx = self._coerce_state_idx(raw_state)
                if target_state_idx is None or not self._state_exists(resolved_entry, target_state_idx):
                    prop_state = self._coerce_state_idx(
                        proposal.get("target_state_idx")
                        if proposal.get("target_state_idx") is not None
                        else proposal.get("state_idx", proposal.get("base_state_idx"))
                    )
                    if self._state_exists(resolved_entry, prop_state):
                        target_state_idx = prop_state
                if (
                    target_state_idx is None
                    and memory_type == "noteworthy"
                    and self._has_noteworthy_placeholder_state0(resolved_entry)
                ):
                    target_state_idx = 0

                if target_state_idx is None:
                    if memory_type == "noteworthy" and self._is_noteworthy_placeholder(resolved_entry):
                        fa["target_state_idx"] = None
                    else:
                        return None, (
                            f"UPDATE {memory_type} {fa['target_id']} requires existing "
                            "target_state_idx"
                        )
                elif not self._state_exists(resolved_entry, target_state_idx):
                    return None, (
                        f"UPDATE {memory_type} {fa['target_id']} target_state_idx "
                        f"{target_state_idx} not found"
                    )
                else:
                    fa["target_state_idx"] = target_state_idx

                if (
                    structured
                    and fa.get("action_type") == "UPDATE"
                    and memory_type == "character"
                    and target_state_idx is not None
                ):
                    base_state = next(
                        (
                            s for s in getattr(resolved_entry, "states", []) or []
                            if getattr(s, "state_idx", None) == target_state_idx
                        ),
                        None,
                    )
                    if base_state is not None:
                        if full_dictionary_tracking:
                            before_features = complete_state_features(
                                memory_type,
                                getattr(base_state, "state_features", {}) or {},
                            )
                            after_features = complete_state_features(
                                memory_type,
                                fa.get("proposed_state_features") or {},
                            )
                            changed_keys = state_feature_changed_keys(
                                memory_type,
                                before_features,
                                after_features,
                            )
                        else:
                            before_features = normalize_dynamic_state_features(
                                getattr(base_state, "state_features", {}) or {},
                            )
                            after_features = merge_dynamic_state_features(
                                before_features,
                                fa.get("proposed_state_features") or {},
                                fa.get("removed_state_feature_keys") or [],
                            )
                            fa["proposed_state_features"] = after_features
                            changed_keys = dynamic_state_feature_changed_keys(
                                before_features,
                                after_features,
                            )
                        fa["changed_keys"] = changed_keys
                        fa["changed_state_features_before"] = {
                            key: before_features.get(key) for key in changed_keys
                        }
                        fa["changed_state_features_after"] = {
                            key: after_features.get(key) for key in changed_keys
                        }
                        fa.setdefault("state_feature_validation", {})
                        fa["state_feature_validation"].update({
                            "changed_keys": changed_keys,
                            "base_state_idx": target_state_idx,
                        })
                        if not changed_keys:
                            fa["action_type"] = "NONE"
                            fa["proposed_text"] = None
                            return fa, (
                                "structured-state-guard: no tracked state "
                                "feature changed; downgraded to NONE"
                            )
                        state_feature_note = (
                            "structured-state-guard: changed_keys="
                            + ",".join(changed_keys)
                        )

        return fa, state_feature_note or "ok"


    def _resolve_environment_identifier_from_action(
        self,
        action: Dict,
        proposal: Optional[Dict] = None,
        *,
        current_environment_idx: Optional[int] = None,
    ) -> Optional[str]:
        proposal = proposal or {}
        for source in (action, proposal):
            if str(source.get("memory_type") or "").lower() == "environment":
                for key in ("target_id", "target_name", "identifier", "name"):
                    value = source.get(key)
                    if not value:
                        continue
                    entry, status = self._resolve_memory_target("environment", value)
                    if status == "resolved":
                        return getattr(entry, "identifier", None) or entry.name
                    return str(value)
            for key in ("associated_environment", "attached_environment", "environment", "environment_identifier"):
                value = source.get(key)
                if value:
                    entry, status = self._resolve_memory_target("environment", value)
                    if status == "resolved":
                        return getattr(entry, "identifier", None) or entry.name
                    return str(value)
        if current_environment_idx is not None:
            entry = next(
                (
                    e for e in self.environment_memory
                    if getattr(e, "environment_idx", None) == current_environment_idx
                    and getattr(e, "status", "active") == "active"
                ),
                None,
            )
            if entry is not None:
                return getattr(entry, "identifier", None) or entry.name
        return None


    def _sync_active_state_idx_from_maps(
        self,
        shot_idx: int,
        shot_descriptions: List[ShotBriefDescription],
    ) -> None:
        """Refresh ``entry.active_state_idx`` (and entry-level mirror fields)
        for every active character / environment from the current shot's
        first-frame state maps.

        ``active_state_idx`` is a derived cache. The first-frame-only
        state maps are the active planning source.
        """
        if shot_idx < 0 or shot_idx >= len(shot_descriptions):
            return
        shot = shot_descriptions[shot_idx]

        def _pick(maps: List[Optional[Dict[str, int]]], key: str) -> Optional[int]:
            for m in maps:
                if m and key in m:
                    try:
                        return int(m[key])
                    except (TypeError, ValueError):
                        continue
            return None

        def _paths_exist(paths: Dict[str, str]) -> bool:
            return bool(paths) and all(os.path.exists(p) for p in paths.values())

        def _image_exists(path: Optional[str]) -> bool:
            return bool(path) and os.path.exists(path)

        for entry in self.character_memory:
            if entry.status != "active":
                continue
            new_idx = _pick([getattr(shot, "character_state_map", None)], entry.identifier)
            if new_idx is None or new_idx == entry.active_state_idx:
                continue
            if not (0 <= new_idx < len(entry.states)):
                logger.warning(
                    "sync active_state_idx: character %s map points to "
                    "state_%d but only %d states exist; skipping",
                    entry.identifier, new_idx, len(entry.states),
                )
                continue
            st = entry.states[new_idx]
            if not _paths_exist(st.portrait_paths):
                logger.warning(
                    "sync active_state_idx: character %s state_%d has no "
                    "complete portrait assets; skipping",
                    entry.identifier, new_idx,
                )
                continue
            prev_idx = entry.active_state_idx
            entry.active_state_idx = new_idx
            entry.state_description = st.state_description
            entry.portrait_paths = dict(st.portrait_paths)
            entry.state_label = st.state_label
            logger.info(
                "sync active_state_idx: character %s %d \u2192 %d (from shot %d maps)",
                entry.identifier, prev_idx, new_idx, shot_idx,
            )

        for entry in self.environment_memory:
            if entry.status != "active":
                continue
            new_idx = _pick([getattr(shot, "env_state_map", None)], entry.identifier)
            if new_idx is None or new_idx == entry.active_state_idx:
                continue
            if not (0 <= new_idx < len(entry.states)):
                logger.warning(
                    "sync active_state_idx: env %s map points to "
                    "state_%d but only %d states exist; skipping",
                    entry.identifier, new_idx, len(entry.states),
                )
                continue
            st = entry.states[new_idx]
            if not _image_exists(st.image_path):
                logger.warning(
                    "sync active_state_idx: env %s state_%d has no image "
                    "asset; skipping",
                    entry.identifier, new_idx,
                )
                continue
            prev_idx = entry.active_state_idx
            entry.active_state_idx = new_idx
            entry.state_description = st.state_description
            entry.image_path = st.image_path
            logger.info(
                "sync active_state_idx: env %s %d \u2192 %d (from shot %d maps)",
                entry.identifier, prev_idx, new_idx, shot_idx,
            )

        for entry in self.noteworthy_memory:
            if entry.status != "active":
                continue
            keys = [entry.name, entry.entry_id, getattr(entry, "identifier", "")]
            new_idx = None
            note_map = getattr(shot, "noteworthy_state_map", None) or {}
            for key in keys:
                if key and key in note_map:
                    try:
                        new_idx = int(note_map[key])
                    except (TypeError, ValueError):
                        new_idx = None
                    break
            if new_idx is None or new_idx == getattr(entry, "active_state_idx", 0):
                continue
            if not (0 <= new_idx < len(entry.states)):
                logger.warning(
                    "sync active_state_idx: noteworthy %s map points to "
                    "state_%d but only %d states exist; skipping",
                    entry.name, new_idx, len(entry.states),
                )
                continue
            st = entry.states[new_idx]
            if not _image_exists(st.image_path):
                logger.warning(
                    "sync active_state_idx: noteworthy %s state_%d has no "
                    "image asset; skipping",
                    entry.name, new_idx,
                )
                continue
            prev_idx = getattr(entry, "active_state_idx", 0)
            entry.active_state_idx = new_idx
            entry.state_description = st.state_description
            entry.image_path = st.image_path
            logger.info(
                "sync active_state_idx: noteworthy %s %d \u2192 %d (from shot %d maps)",
                entry.name, prev_idx, new_idx, shot_idx,
            )

    def _sync_active_state_idx_after_retriever(
        self,
        shot_idx: int,
        shot_descriptions: List[ShotBriefDescription],
    ) -> None:
        """Sync fallback active state from retriever's planned target shot."""
        target_idx = shot_idx + 1 if shot_idx + 1 < len(shot_descriptions) else shot_idx
        self._sync_active_state_idx_from_maps(target_idx, shot_descriptions)

    def _retriever_idx_catalog(self) -> Dict[str, Dict[int, Any]]:
        """Return active retriever entries keyed by their planning indices."""
        catalog: Dict[str, Dict[int, Any]] = {
            "environment": {},
            "character": {},
            "noteworthy": {},
        }

        def _add(kind: str, entry: Any, attr: str) -> None:
            if getattr(entry, "status", "") != "active":
                return
            try:
                idx = int(getattr(entry, attr, -1))
            except (TypeError, ValueError):
                return
            if idx >= 0:
                existing = catalog[kind].get(idx)
                if existing is not None:
                    logger.error(
                        "Duplicate active %s planning index %s: keeping %s and "
                        "ignoring %s",
                        kind,
                        idx,
                        getattr(
                            existing,
                            "entry_id",
                            getattr(existing, "name", "<unknown>"),
                        ),
                        getattr(
                            entry,
                            "entry_id",
                            getattr(entry, "name", "<unknown>"),
                        ),
                    )
                    return
                catalog[kind][idx] = entry

        for entry in self.environment_memory:
            _add("environment", entry, "environment_idx")
        for entry in self.character_memory:
            _add("character", entry, "character_idx")
        for entry in self.noteworthy_memory:
            _add("noteworthy", entry, "noteworthy_idx")
        return catalog

    @staticmethod
    def _retriever_state_indices(entry: Any) -> Set[int]:
        out: Set[int] = set()
        for state in getattr(entry, "states", None) or []:
            if hasattr(state, "portrait_paths"):
                paths = getattr(state, "portrait_paths", {}) or {}
                if not paths or not all(os.path.exists(p) for p in paths.values()):
                    continue
            elif hasattr(state, "image_path"):
                path = getattr(state, "image_path", None)
                if not path or not os.path.exists(path):
                    continue
            try:
                out.add(int(state.state_idx))
            except (TypeError, ValueError):
                continue
        if not out and getattr(entry, "image_path", None):
            try:
                out.add(int(getattr(entry, "active_state_idx", 0)))
            except (TypeError, ValueError):
                out.add(0)
        return out

    @staticmethod
    def _retriever_preferred_key(kind: str, entry: Any) -> str:
        if kind in {"character", "environment"}:
            return str(getattr(entry, "identifier", "") or entry.name or entry.entry_id)
        return str(getattr(entry, "name", "") or getattr(entry, "identifier", "") or entry.entry_id)

    @staticmethod
    def _retriever_key_aliases(entry: Any) -> List[str]:
        aliases: List[str] = []
        for value in (
            getattr(entry, "identifier", ""),
            getattr(entry, "name", ""),
            getattr(entry, "entry_id", ""),
        ):
            value = str(value or "").strip()
            if value and value not in aliases:
                aliases.append(value)
        return aliases


    def _retriever_safe_active_state_idx(self, entry: Any) -> int:
        valid = sorted(self._retriever_state_indices(entry))
        try:
            active = int(getattr(entry, "active_state_idx", 0))
        except (TypeError, ValueError):
            active = valid[0] if valid else 0
        if not valid or active in valid:
            return active
        return valid[0]

    def _validate_next_shot_plan(
        self,
        plan: Dict,
        current_shot_idx: int,
        total_shots: int,
    ) -> Tuple[Dict, List[str]]:
        """Validate and normalize a retriever plan before it mutates storyboard."""
        errors: List[str] = []
        clean: Dict[str, Any] = {}
        expected_idx = current_shot_idx + 1
        if not isinstance(plan, dict):
            return {"shot_idx": expected_idx}, ["next_shot_plan must be an object"]
        if expected_idx < 0 or expected_idx >= total_shots:
            return {"shot_idx": expected_idx}, [f"shot_idx {expected_idx} is outside storyboard range"]

        try:
            sidx = int(plan.get("shot_idx", expected_idx))
        except (TypeError, ValueError):
            sidx = expected_idx
        if sidx != expected_idx:
            logger.warning("Normalizing retriever shot_idx %s to expected %s", sidx, expected_idx)
        clean["shot_idx"] = expected_idx

        catalog = self._retriever_idx_catalog()
        env_entries = catalog["environment"]
        char_entries = catalog["character"]
        note_entries = catalog["noteworthy"]

        if "env_idx" not in plan and env_entries:
            errors.append("env_idx is missing")
            env_idx: Optional[int] = None
        else:
            env_idx = None
            if plan.get("env_idx") is not None:
                try:
                    env_idx = int(plan.get("env_idx"))
                except (TypeError, ValueError):
                    errors.append(f"env_idx must be an integer, got {plan.get('env_idx')!r}")
                    env_idx = None
        if env_idx is not None:
            if env_idx == -1:
                clean["env_idx"] = -1
            elif env_idx not in env_entries:
                errors.append(f"env_idx {env_idx} is not an active environment memory index")
            else:
                clean["env_idx"] = env_idx

        def _clean_idx_list(field: str, entries: Dict[int, Any]) -> List[int]:
            raw = plan.get(field)
            if field not in plan:
                errors.append(f"{field} is missing")
                return []
            if not isinstance(raw, list):
                errors.append(f"{field} must be a list")
                return []
            selected: List[int] = []
            for item in raw:
                try:
                    idx = int(item)
                except (TypeError, ValueError):
                    errors.append(f"{field} contains non-integer value {item!r}")
                    continue
                if idx not in entries:
                    errors.append(f"{field} contains inactive or unknown index {idx}")
                    continue
                if idx not in selected:
                    selected.append(idx)
            return selected

        char_idxs = _clean_idx_list("visible_character_idxs", char_entries)
        note_idxs = _clean_idx_list("noteworthy_idxs", note_entries)
        clean["visible_character_idxs"] = char_idxs
        clean["noteworthy_idxs"] = note_idxs

        def _clean_state_map(
            field: str,
            kind: str,
            entries: Dict[int, Any],
            selected_idxs: List[int],
        ) -> Dict[str, int]:
            raw = plan.get(field)
            if field not in plan:
                errors.append(f"{field} is missing")
                raw = {}
            if not isinstance(raw, dict):
                errors.append(f"{field} must be an object")
                raw = {}

            alias_to_idx: Dict[str, int] = {}
            for idx, entry in entries.items():
                for alias in self._retriever_key_aliases(entry):
                    alias_to_idx[alias] = idx

            out: Dict[str, int] = {}
            matched: Set[int] = set()
            selected_set = set(selected_idxs)
            for key, value in raw.items():
                key_s = str(key)
                idx = alias_to_idx.get(key_s)
                if idx is None:
                    errors.append(f"{field} key {key_s!r} does not match any active {kind} entry")
                    continue
                if idx not in selected_set:
                    errors.append(f"{field} key {key_s!r} refers to {kind} idx {idx}, which is not selected")
                    continue
                try:
                    state_idx = int(value)
                except (TypeError, ValueError):
                    errors.append(f"{field}[{key_s!r}] must be an integer state_idx")
                    continue
                valid_states = self._retriever_state_indices(entries[idx])
                if state_idx not in valid_states:
                    errors.append(
                        f"{field}[{key_s!r}] state_idx {state_idx} does not exist; "
                        f"valid states are {sorted(valid_states)}"
                    )
                    continue
                out[self._retriever_preferred_key(kind, entries[idx])] = state_idx
                matched.add(idx)
            for idx in selected_idxs:
                if idx not in matched:
                    preferred = self._retriever_preferred_key(kind, entries[idx])
                    errors.append(f"{field} is missing selected {kind} idx {idx} key {preferred!r}")
            return out

        selected_env_idxs = [env_idx] if env_idx is not None and env_idx in env_entries else []
        clean["character_state_map"] = _clean_state_map(
            "character_state_map", "character", char_entries, char_idxs,
        )
        clean["env_state_map"] = _clean_state_map(
            "env_state_map", "environment", env_entries, selected_env_idxs,
        )
        clean["noteworthy_state_map"] = _clean_state_map(
            "noteworthy_state_map", "noteworthy", note_entries, note_idxs,
        )

        return clean, errors

    @staticmethod
    def _retriever_error_groups(errors: List[str]) -> Set[str]:
        groups: Set[str] = set()
        for err in errors or []:
            text = str(err)
            if "noteworthy-character conflict:" in text:
                groups.add("noteworthy")
                continue
            if "next_shot_plan must be an object" in text:
                groups.update({"environment", "character", "noteworthy"})
            if "env_idx" in text or "env_state_map" in text:
                groups.add("environment")
            if "visible_character_idxs" in text or "character_state_map" in text:
                groups.add("character")
            if "noteworthy_idxs" in text or "noteworthy_state_map" in text:
                groups.add("noteworthy")
        return groups

    @staticmethod
    def _retriever_without_groups(plan: Dict, groups: Set[str]) -> Dict:
        out = dict(plan or {})
        if "environment" in groups:
            out.pop("env_idx", None)
            out.pop("env_state_map", None)
        if "character" in groups:
            out.pop("visible_character_idxs", None)
            out.pop("character_state_map", None)
        if "noteworthy" in groups:
            out.pop("noteworthy_idxs", None)
            out.pop("noteworthy_state_map", None)
        return out

    @staticmethod
    def _retriever_merge_repaired_groups(base_plan: Dict, repaired_fields: Dict, groups: Set[str]) -> Dict:
        out = dict(base_plan or {})
        repaired_fields = repaired_fields or {}
        if "environment" in groups:
            if "env_idx" in repaired_fields:
                out["env_idx"] = repaired_fields.get("env_idx")
            if "env_state_map" in repaired_fields:
                out["env_state_map"] = repaired_fields.get("env_state_map")
        if "character" in groups:
            if "visible_character_idxs" in repaired_fields:
                out["visible_character_idxs"] = repaired_fields.get("visible_character_idxs")
            if "character_state_map" in repaired_fields:
                out["character_state_map"] = repaired_fields.get("character_state_map")
        if "noteworthy" in groups:
            if "noteworthy_idxs" in repaired_fields:
                out["noteworthy_idxs"] = repaired_fields.get("noteworthy_idxs")
            if "noteworthy_state_map" in repaired_fields:
                out["noteworthy_state_map"] = repaired_fields.get("noteworthy_state_map")
        return out

    @staticmethod
    def _retriever_no_reference_fallback_for_groups(plan: Dict, groups: Set[str]) -> Dict:
        """Clear only failed groups so retrieval uses no reference image for them."""
        out = dict(plan or {})
        if "environment" in groups:
            out["env_idx"] = -1
            out["env_state_map"] = {}
        if "character" in groups:
            out["visible_character_idxs"] = []
            out["character_state_map"] = {}
        if "noteworthy" in groups:
            out["noteworthy_idxs"] = []
            out["noteworthy_state_map"] = {}
        return out

    def _build_trainable_slim_direct_retriever_input(
        self,
        *,
        shot_idx: int,
        next_shot_visual_desc: str,
        interactive_user_edits: Optional[List[Dict[str, Any]]] = None,
        created_state_refs: Optional[Set[Tuple[str, int, int]]] = None,
    ) -> Dict[str, Any]:
        """Build the fixed-slot retriever input with all selectable memory states."""
        catalog = self._retriever_idx_catalog()
        created_state_refs = created_state_refs or set()

        available_memory: List[Dict[str, Any]] = []
        for memory_type in ("character", "environment", "noteworthy"):
            for idx, entry in sorted(catalog[memory_type].items()):
                valid_state_idxs = self._retriever_state_indices(entry)
                if not valid_state_idxs:
                    continue
                states: List[Dict[str, Any]] = []
                for state in sorted(
                    getattr(entry, "states", None) or [],
                    key=lambda item: int(getattr(item, "state_idx", 0)),
                ):
                    try:
                        state_idx = int(getattr(state, "state_idx", -1))
                    except (TypeError, ValueError):
                        continue
                    if state_idx not in valid_state_idxs:
                        continue
                    row = self._fixed_slot_memory_state(memory_type, state)
                    row["created_in_current_shot"] = (memory_type, idx, state_idx) in created_state_refs
                    states.append(row)

                if not states:
                    continue
                static_description = (
                    getattr(entry, "static_features", "")
                    if memory_type in {"character", "environment"}
                    else getattr(entry, "description", "")
                )
                available_memory.append({
                    "type": memory_type,
                    "idx": idx,
                    "id": str(getattr(entry, "entry_id", "") or ""),
                    "name": str(getattr(entry, "name", "") or ""),
                    "static_description": str(static_description or ""),
                    "active_state_idx": self._retriever_safe_active_state_idx(
                        entry
                    ),
                    "states": states,
                })

        return {
            "next_shot": {
                "visual_description": str(next_shot_visual_desc or ""),
                "user_edits": copy.deepcopy(interactive_user_edits or []),
            },
            "available_memory": available_memory,
        }

    def _retriever_direct_created_state_refs(
        self,
        executed_actions: List[Dict[str, Any]],
    ) -> Set[Tuple[str, int, int]]:
        """Resolve newly materialized states without exposing action logs."""
        refs: Set[Tuple[str, int, int]] = set()
        idx_attrs = {
            "character": "character_idx",
            "environment": "environment_idx",
            "noteworthy": "noteworthy_idx",
        }
        for executed in executed_actions or []:
            result = executed.get("result") or {}
            if not result.get("ok"):
                continue
            memory_type = str(result.get("memory_type") or "").lower()
            if memory_type not in idx_attrs:
                continue
            target_id = result.get("target_id")
            entry = self._retriever_memory_entry(memory_type, target_id)
            if entry is None or getattr(entry, "status", "active") != "active":
                continue
            try:
                idx = int(getattr(entry, idx_attrs[memory_type]))
            except (TypeError, ValueError):
                continue
            state_idx = self._coerce_state_idx(result.get("target_state_idx"))
            if (
                state_idx is None
                and str(result.get("action_type") or "").upper() == "ADD"
            ):
                state_idx = 0
            if state_idx is not None:
                refs.add((memory_type, idx, state_idx))
        return refs

    def _retriever_selections_to_plan(
        self,
        selections: List[Dict[str, Any]],
        *,
        next_shot_idx: int,
    ) -> Dict[str, Any]:
        """Translate the direct model contract to the legacy storyboard fields."""
        catalog = self._retriever_idx_catalog()
        plan: Dict[str, Any] = {
            "shot_idx": int(next_shot_idx),
            "env_idx": -1,
            "visible_character_idxs": [],
            "noteworthy_idxs": [],
            "character_state_map": {},
            "env_state_map": {},
            "noteworthy_state_map": {},
        }
        for selection in selections or []:
            memory_type = str(selection.get("type") or "")
            idx = int(selection["idx"])
            state_idx = int(selection["state_idx"])
            entry = catalog[memory_type][idx]
            key = self._retriever_preferred_key(memory_type, entry)
            if memory_type == "character":
                plan["visible_character_idxs"].append(idx)
                plan["character_state_map"][key] = state_idx
            elif memory_type == "environment":
                plan["env_idx"] = idx
                plan["env_state_map"][key] = state_idx
            else:
                plan["noteworthy_idxs"].append(idx)
                plan["noteworthy_state_map"][key] = state_idx
        return plan

    def _retriever_plan_to_selections(self, plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Translate a validated storyboard plan to canonical model selections."""
        catalog = self._retriever_idx_catalog()

        def _state_idx(
            memory_type: str,
            idx: int,
            state_map: Any,
        ) -> Optional[int]:
            if not isinstance(state_map, dict):
                return None
            entry = catalog[memory_type].get(idx)
            if entry is None:
                return None
            aliases = set(self._retriever_key_aliases(entry))
            for key, value in state_map.items():
                if str(key) not in aliases:
                    continue
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
            return None

        selections: List[Dict[str, Any]] = []
        groups = (
            (
                "character",
                plan.get("visible_character_idxs") or [],
                plan.get("character_state_map") or {},
            ),
            (
                "environment",
                (
                    [plan.get("env_idx")]
                    if plan.get("env_idx") is not None
                    and int(plan.get("env_idx")) >= 0
                    else []
                ),
                plan.get("env_state_map") or {},
            ),
            (
                "noteworthy",
                plan.get("noteworthy_idxs") or [],
                plan.get("noteworthy_state_map") or {},
            ),
        )
        for memory_type, raw_indices, state_map in groups:
            for raw_idx in sorted({int(value) for value in raw_indices}):
                state_idx = _state_idx(memory_type, raw_idx, state_map)
                if state_idx is None:
                    continue
                selections.append({
                    "type": memory_type,
                    "idx": raw_idx,
                    "state_idx": state_idx,
                })
        return selections

    def _validate_retriever_direct_selections(
        self,
        response: Any,
    ) -> Tuple[List[Dict[str, Any]], List[str], Set[str]]:
        """Validate the training-aligned three-slot retriever model output."""
        ordered_groups = ("character", "environment", "noteworthy")
        all_groups = set(ordered_groups)
        if not isinstance(response, dict):
            return [], ["retriever response must be an object"], set(all_groups)

        if list(response) != list(ordered_groups):
            return [], [
                "retriever top-level keys must be character, environment, "
                "noteworthy in order"
            ], set(all_groups)

        # Match the training parser: any malformed slot invalidates the entire
        # completion. Catalog/state validity below remains category-local so a
        # legal category can still be used when another selects an unavailable
        # production-memory item.
        slot_errors: List[str] = []
        raw_by_group: Dict[str, List[Any]] = {}
        for memory_type in ordered_groups:
            raw_slot = response[memory_type]
            if (
                not isinstance(raw_slot, dict)
                or set(raw_slot) != {"decision", "selections"}
            ):
                slot_errors.append(
                    f"{memory_type} slot must contain decision and selections only"
                )
                continue
            decision = raw_slot.get("decision")
            raw_selections = raw_slot.get("selections")
            if decision not in {"SELECT", "EMPTY"} or not isinstance(
                raw_selections, list
            ):
                slot_errors.append(
                    f"{memory_type} slot has invalid decision or selections"
                )
                continue
            if (decision == "SELECT") != bool(raw_selections):
                slot_errors.append(
                    f"{memory_type} decision contradicts selections"
                )
                continue
            if memory_type == "environment" and len(raw_selections) > 1:
                slot_errors.append(
                    "environment slot may contain at most one selection"
                )
                continue

            seen_indices: Set[int] = set()
            for position, raw in enumerate(raw_selections):
                if (
                    not isinstance(raw, dict)
                    or set(raw) != {"idx", "state_idx"}
                ):
                    slot_errors.append(
                        f"{memory_type}.selections[{position}] must contain "
                        "idx and state_idx only"
                    )
                    continue
                idx = raw.get("idx")
                state_idx = raw.get("state_idx")
                if (
                    isinstance(idx, bool)
                    or isinstance(state_idx, bool)
                    or not isinstance(idx, int)
                    or not isinstance(state_idx, int)
                    or idx < 0
                    or state_idx < 0
                ):
                    slot_errors.append(
                        f"{memory_type}.selections[{position}] requires "
                        "non-negative integer idx and state_idx"
                    )
                    continue
                if idx in seen_indices:
                    slot_errors.append(
                        f"{memory_type} slot has duplicate entity idx {idx}"
                    )
                    continue
                seen_indices.add(idx)
            raw_by_group[memory_type] = raw_selections

        if slot_errors:
            return [], slot_errors, set(all_groups)

        catalog = self._retriever_idx_catalog()
        clean: List[Dict[str, Any]] = []
        errors: List[str] = []
        invalid_groups: Set[str] = set()
        for memory_type in ordered_groups:
            for position, raw in enumerate(raw_by_group[memory_type]):
                idx = raw["idx"]
                state_idx = raw["state_idx"]
                entry = catalog[memory_type].get(idx)
                if entry is None:
                    errors.append(
                        f"{memory_type} selection idx {idx} is not active"
                    )
                    invalid_groups.add(memory_type)
                    continue
                valid_state_idxs = self._retriever_state_indices(entry)
                if state_idx not in valid_state_idxs:
                    errors.append(
                        f"{memory_type} idx {idx} state_idx {state_idx} is not "
                        f"usable; valid states are {sorted(valid_state_idxs)}"
                    )
                    invalid_groups.add(memory_type)
                    continue
                clean.append({
                    "type": memory_type,
                    "idx": idx,
                    "state_idx": state_idx,
                })
        order = {"character": 0, "environment": 1, "noteworthy": 2}
        clean.sort(key=lambda item: (order[item["type"]], item["idx"]))
        return clean, errors, invalid_groups

    @staticmethod
    def _retriever_selections_to_fixed_slots(
        selections: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Expose canonical retriever selections in the model's three-slot ABI."""
        grouped: Dict[str, List[Dict[str, int]]] = {
            "character": [],
            "environment": [],
            "noteworthy": [],
        }
        for selection in selections or []:
            memory_type = str(selection.get("type") or "")
            if memory_type not in grouped:
                continue
            grouped[memory_type].append({
                "idx": int(selection["idx"]),
                "state_idx": int(selection["state_idx"]),
            })
        return {
            memory_type: {
                "decision": "SELECT" if grouped[memory_type] else "EMPTY",
                "selections": sorted(
                    grouped[memory_type],
                    key=lambda item: (item["idx"], item["state_idx"]),
                ),
            }
            for memory_type in ("character", "environment", "noteworthy")
        }

    @staticmethod
    def _retriever_plan_from_shot_description(
        shot_description: Any,
        *,
        shot_idx: int,
    ) -> Dict[str, Any]:
        """Read the existing next-shot plan used for deterministic fallback."""
        return {
            "shot_idx": int(shot_idx),
            "env_idx": getattr(shot_description, "env_idx", -1),
            "visible_character_idxs": list(
                getattr(shot_description, "visible_character_idxs", []) or []
            ),
            "noteworthy_idxs": list(
                getattr(shot_description, "noteworthy_idxs", []) or []
            ),
            "character_state_map": dict(
                getattr(shot_description, "character_state_map", {}) or {}
            ),
            "env_state_map": dict(
                getattr(shot_description, "env_state_map", {}) or {}
            ),
            "noteworthy_state_map": dict(
                getattr(shot_description, "noteworthy_state_map", {}) or {}
            ),
        }

    async def _retriever_plan_next_shot_direct(
        self,
        *,
        shot_idx: int,
        shot_descriptions: List[ShotBriefDescription],
        executed_actions: Optional[List[Dict[str, Any]]] = None,
        training_captures: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run one compact retriever call and repair only with controller rules."""
        next_idx = shot_idx + 1
        next_shot = shot_descriptions[next_idx]
        next_visual_desc = str(getattr(next_shot, "visual_desc", "") or "")
        interactive_user_edits = self._active_interactive_edits_for_shot(next_idx)
        direct_input = self._build_trainable_slim_direct_retriever_input(
            shot_idx=shot_idx,
            next_shot_visual_desc=next_visual_desc,
            interactive_user_edits=interactive_user_edits,
            created_state_refs=self._retriever_direct_created_state_refs(
                executed_actions or []
            ),
        )
        capture: Dict[str, Any] = {}
        if training_captures is not None:
            training_captures["initial"] = capture
        try:
            response = await self.controller.retriever_storyboard_sync(
                shot_idx=shot_idx,
                direct_input=direct_input,
                capture_input=capture if training_captures is not None else None,
            )
        except Exception as exc:
            logger.warning("Direct retriever planning failed: %s", exc)
            response = {"error": str(exc)}

        selections, selection_errors, invalid_groups = (
            self._validate_retriever_direct_selections(response)
        )
        if isinstance(response, dict) and response.get("error"):
            selection_errors.append(str(response["error"]))
            invalid_groups.update({"character", "environment", "noteworthy"})

        candidate = self._retriever_selections_to_plan(
            selections,
            next_shot_idx=next_idx,
        )
        clean_candidate, plan_errors = self._validate_next_shot_plan(
            candidate,
            current_shot_idx=shot_idx,
            total_shots=len(shot_descriptions),
        )
        invalid_groups.update(self._retriever_error_groups(plan_errors))
        validation_errors = selection_errors + plan_errors
        final_plan = clean_candidate
        plan_source = "initial"

        if invalid_groups:
            existing_raw = self._retriever_plan_from_shot_description(
                next_shot,
                shot_idx=next_idx,
            )
            existing_clean, existing_errors = self._validate_next_shot_plan(
                existing_raw,
                current_shot_idx=shot_idx,
                total_shots=len(shot_descriptions),
            )
            existing_invalid_groups = self._retriever_error_groups(existing_errors)
            final_plan = dict(clean_candidate)
            for group in sorted(invalid_groups):
                if group not in existing_invalid_groups:
                    final_plan = self._retriever_merge_repaired_groups(
                        final_plan,
                        existing_clean,
                        {group},
                    )
                    plan_source = "controller_existing_plan_fallback"
                else:
                    final_plan = self._retriever_no_reference_fallback_for_groups(
                        final_plan,
                        {group},
                    )
                    plan_source = "controller_no_reference_fallback"

            final_plan, fallback_errors = self._validate_next_shot_plan(
                final_plan,
                current_shot_idx=shot_idx,
                total_shots=len(shot_descriptions),
            )
            if fallback_errors:
                failed_groups = self._retriever_error_groups(fallback_errors)
                final_plan = self._retriever_no_reference_fallback_for_groups(
                    final_plan,
                    failed_groups,
                )
                final_plan, final_errors = self._validate_next_shot_plan(
                    final_plan,
                    current_shot_idx=shot_idx,
                    total_shots=len(shot_descriptions),
                )
                validation_errors.extend(fallback_errors)
                validation_errors.extend(final_errors)
                plan_source = "controller_no_reference_fallback"

        final_selections = self._retriever_plan_to_selections(final_plan)
        return {
            "fixed_slots": self._retriever_selections_to_fixed_slots(
                final_selections
            ),
            # Internal compatibility ABI used by storyboard conversion and old
            # capture readers. This is derived from fixed_slots, never emitted
            # by the retriever policy.
            "selections": final_selections,
            "next_shot_plan": final_plan,
            "validation_errors": validation_errors,
            "repair_attempted": False,
            "plan_source": plan_source,
        }


    def _nearest_retriever_legal_state_idx(self, entry: Any, requested: Any) -> Optional[int]:
        valid = sorted(self._retriever_state_indices(entry))
        if not valid:
            return None
        try:
            requested_idx = int(requested)
        except (TypeError, ValueError):
            return self._retriever_safe_active_state_idx(entry)
        if requested_idx in valid:
            return requested_idx
        lower_or_equal = [idx for idx in valid if idx <= requested_idx]
        if lower_or_equal:
            return lower_or_equal[-1]
        return valid[0]

    def _repair_retriever_plan_state_refs_for_apply(self, plan: Dict) -> Dict:
        """Repair cached retriever plans whose state refs no longer exist locally."""
        repaired = copy.deepcopy(plan or {})
        catalog = self._retriever_idx_catalog()
        env_entries = catalog["environment"]
        char_entries = catalog["character"]
        note_entries = catalog["noteworthy"]

        def _selected_idxs(field: str, entries: Dict[int, Any]) -> List[int]:
            raw = repaired.get(field)
            if not isinstance(raw, list):
                repaired[field] = []
                return []
            selected: List[int] = []
            for item in raw:
                try:
                    idx = int(item)
                except (TypeError, ValueError):
                    logger.warning("Dropping non-integer retriever %s value: %s", field, item)
                    continue
                if idx not in entries:
                    logger.warning(
                        "Dropping retriever %s index %s because it is not active in memory.",
                        field,
                        idx,
                    )
                    continue
                if idx not in selected:
                    selected.append(idx)
            repaired[field] = selected
            return selected

        env_idx: Optional[int] = None
        raw_env_idx = repaired.get("env_idx")
        if raw_env_idx is not None:
            try:
                env_idx = int(raw_env_idx)
            except (TypeError, ValueError):
                env_idx = None
            if env_idx is None or (env_idx != -1 and env_idx not in env_entries):
                logger.warning(
                    "retriever env_idx %s is not active in memory; falling back to no environment reference.",
                    raw_env_idx,
                )
                env_idx = -1
            repaired["env_idx"] = env_idx

        char_idxs = _selected_idxs("visible_character_idxs", char_entries)
        note_idxs = _selected_idxs("noteworthy_idxs", note_entries)
        selected_env_idxs = [env_idx] if env_idx is not None and env_idx in env_entries else []

        def _repair_state_map(
            field: str,
            kind: str,
            entries: Dict[int, Any],
            selected_idxs: List[int],
        ) -> None:
            raw = repaired.get(field)
            if not isinstance(raw, dict):
                raw = {}

            alias_to_idx: Dict[str, int] = {}
            for idx, entry in entries.items():
                for alias in self._retriever_key_aliases(entry):
                    alias_to_idx[str(alias)] = idx

            selected_set = set(selected_idxs)
            out: Dict[str, int] = {}
            used_idxs: Set[int] = set()
            for key, value in raw.items():
                idx = alias_to_idx.get(str(key))
                if idx is None:
                    logger.warning(
                        "Dropping retriever %s key %r because it does not match active %s memory.",
                        field,
                        key,
                        kind,
                    )
                    continue
                if idx not in selected_set:
                    logger.warning(
                        "Dropping retriever %s key %r because %s idx %s is not selected.",
                        field,
                        key,
                        kind,
                        idx,
                    )
                    continue
                fallback_idx = self._nearest_retriever_legal_state_idx(entries[idx], value)
                if fallback_idx is None:
                    logger.warning(
                        "Dropping retriever %s key %r because %s idx %s has no usable state assets.",
                        field,
                        key,
                        kind,
                        idx,
                    )
                    continue
                try:
                    requested_idx = int(value)
                except (TypeError, ValueError):
                    requested_idx = None
                if requested_idx != fallback_idx:
                    logger.warning(
                        "retriever %s[%r] requested missing state_%s; falling back to state_%s.",
                        field,
                        key,
                        value,
                        fallback_idx,
                    )
                out[self._retriever_preferred_key(kind, entries[idx])] = fallback_idx
                used_idxs.add(idx)

            for idx in selected_idxs:
                if idx in used_idxs:
                    continue
                fallback_idx = self._nearest_retriever_legal_state_idx(
                    entries[idx],
                    getattr(entries[idx], "active_state_idx", 0),
                )
                if fallback_idx is None:
                    continue
                preferred = self._retriever_preferred_key(kind, entries[idx])
                logger.warning(
                    "retriever %s missing selected %s idx %s key %r; "
                    "falling back to active state_%s.",
                    field,
                    kind,
                    idx,
                    preferred,
                    fallback_idx,
                )
                out[preferred] = fallback_idx

            repaired[field] = out

        _repair_state_map("character_state_map", "character", char_entries, char_idxs)
        _repair_state_map("env_state_map", "environment", env_entries, selected_env_idxs)
        _repair_state_map("noteworthy_state_map", "noteworthy", note_entries, note_idxs)
        return repaired

    def _apply_next_shot_plan(
        self,
        shot_descriptions: List[ShotBriefDescription],
        plan: Dict,
        current_shot_idx: Optional[int] = None,
    ) -> List[Dict]:
        """Apply the retriever next-shot planning fields."""
        if not isinstance(plan, dict):
            return []
        if current_shot_idx is None:
            return []
        original_plan = copy.deepcopy(plan)
        plan, validation_errors = self._validate_next_shot_plan(
            plan,
            current_shot_idx=current_shot_idx,
            total_shots=len(shot_descriptions),
        )
        if validation_errors:
            repaired_plan = self._repair_retriever_plan_state_refs_for_apply(original_plan)
            repaired, repair_errors = self._validate_next_shot_plan(
                repaired_plan,
                current_shot_idx=current_shot_idx,
                total_shots=len(shot_descriptions),
            )
            if not repair_errors:
                logger.warning(
                    "Applying retriever next-shot plan after state-reference fallback: %s",
                    validation_errors,
                )
                plan = repaired
            else:
                invalid_groups = self._retriever_error_groups(repair_errors)
                fallback_plan = self._retriever_no_reference_fallback_for_groups(
                    repaired,
                    invalid_groups,
                )
                fallback, fallback_errors = self._validate_next_shot_plan(
                    fallback_plan,
                    current_shot_idx=current_shot_idx,
                    total_shots=len(shot_descriptions),
                )
                if fallback_errors:
                    logger.warning(
                        "Ignoring invalid retriever next-shot plan after fallback: %s",
                        fallback_errors,
                    )
                    return []
                logger.warning(
                    "Applying retriever next-shot plan with no-reference fallback "
                    "for groups %s after validation errors: %s",
                    sorted(invalid_groups),
                    validation_errors,
                )
                plan = fallback
        expected_idx = current_shot_idx + 1
        try:
            sidx = int(plan.get("shot_idx", expected_idx))
        except (TypeError, ValueError):
            sidx = expected_idx
        if sidx != expected_idx or sidx < 0 or sidx >= len(shot_descriptions):
            logger.warning("Ignoring retriever next-shot plan outside scope: %s", plan)
            return []

        sd = shot_descriptions[sidx]
        applied: List[Dict] = []
        valid_env_idxs = {
            int(e.environment_idx) for e in self.environment_memory
            if e.status == "active" and e.environment_idx >= 0
        }
        valid_char_idxs = {
            int(e.character_idx) for e in self.character_memory
            if e.status == "active" and e.character_idx >= 0
        }
        valid_note_idxs = {
            int(getattr(e, "noteworthy_idx", -1)) for e in self.noteworthy_memory
            if e.status == "active" and getattr(e, "noteworthy_idx", -1) >= 0
        }

        def _set_scalar(field: str, value: object) -> None:
            if value is None:
                return
            try:
                int_value = int(value)
            except (TypeError, ValueError):
                logger.warning("Ignoring retriever %s with non-int value: %s", field, value)
                return
            if int_value < 0 and not (field == "env_idx" and int_value == -1):
                logger.warning("Ignoring retriever %s with negative value: %s", field, value)
                return
            if field == "env_idx" and int_value != -1 and valid_env_idxs and int_value not in valid_env_idxs:
                logger.warning("Ignoring retriever env_idx outside active environment memory: %s", value)
                return
            setattr(sd, field, int_value)
            applied.append({"shot_idx": sidx, "field": field, "value": int_value})

        def _set_int_list(field: str, values: object, valid_values: set) -> None:
            if values is None:
                return
            if not isinstance(values, list):
                logger.warning("Ignoring retriever %s with non-list value: %s", field, values)
                return
            clean: List[int] = []
            for item in values:
                try:
                    v = int(item)
                except (TypeError, ValueError):
                    continue
                if v >= 0 and (not valid_values or v in valid_values) and v not in clean:
                    clean.append(v)
            setattr(sd, field, clean)
            applied.append({"shot_idx": sidx, "field": field, "value": clean})

        def _set_state_map(field: str, mapping: object) -> None:
            if mapping is None:
                return
            if not isinstance(mapping, dict):
                logger.warning("Ignoring retriever %s with non-dict value: %s", field, mapping)
                return
            clean: Dict[str, int] = {}
            for key, value in mapping.items():
                if key is None:
                    continue
                try:
                    v = int(value)
                except (TypeError, ValueError):
                    continue
                if v >= 0:
                    clean[str(key)] = v
            setattr(sd, field, clean)
            applied.append({"shot_idx": sidx, "field": field, "value": clean})

        _set_scalar("env_idx", plan.get("env_idx"))
        _set_int_list("visible_character_idxs", plan.get("visible_character_idxs"), valid_char_idxs)
        _set_int_list("noteworthy_idxs", plan.get("noteworthy_idxs"), valid_note_idxs)
        _set_state_map("character_state_map", plan.get("character_state_map"))
        _set_state_map("env_state_map", plan.get("env_state_map"))
        _set_state_map("noteworthy_state_map", plan.get("noteworthy_state_map"))
        return applied

    @staticmethod
    def _shot_description_dump_for_storyboard(shot_description) -> Dict:
        """Dump the current storyboard planning object."""
        data = shot_description.model_dump()
        return data

    def _persist_storyboard_snapshot(
        self, shot_descriptions: List, shot_idx: int,
    ) -> None:
        """Archive the existing storyboard.json and write the planned one back.

        Mirrors the pipeline's ``_save_storyboard`` format so downstream
        consumers (and re-runs) read a consistent file.
        """
        import time
        storyboard_path = os.path.join(self.working_dir, "storyboard.json")
        archive_dir = os.path.join(self.working_dir, "storyboard_archive")
        os.makedirs(archive_dir, exist_ok=True)

        # Archive the previous file (if any) before overwriting.
        if os.path.exists(storyboard_path):
            ts = time.strftime("%Y%m%d-%H%M%S")
            archived = os.path.join(
                archive_dir, f"storyboard_pre_shot{shot_idx}_{ts}.json",
            )
            try:
                with open(storyboard_path, "r", encoding="utf-8") as fr, \
                     open(archived, "w", encoding="utf-8") as fw:
                    fw.write(fr.read())
            except Exception as e:
                logger.warning("storyboard archive failed: %s", e)

        # Write the planned storyboard back.
        try:
            with open(storyboard_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        self._shot_description_dump_for_storyboard(sd)
                        for sd in shot_descriptions
                    ],
                    f, ensure_ascii=False, indent=4,
                )
        except Exception as e:
            logger.warning("storyboard save failed: %s", e)

    def _write_memory_trace(
        self,
        *,
        out_path: str,
        shot_idx: int,
        sampling_report: Dict,
        mosaic_paths: Dict[int, str],
        round_a: Dict,
        proposals: List[Dict],
        verify_results: List[Dict],
        executed: List[Dict],
        retriever_result: Dict,
        log_summary: Dict,
    ) -> None:
        """Write a Markdown trace of this shot's agentic-memory processing."""
        lines: List[str] = []
        lines.append(f"# Shot {shot_idx} memory trace\n")

        # -------- Stage 0 --------
        lines.append("## Stage 0 — Frame sampling")
        seconds = sampling_report.get("seconds", {})
        total = len(seconds)
        lines.append(
            f"- seconds: {total}  |  mosaics built: {len(mosaic_paths)}"
        )
        for sec_key in sorted(seconds.keys(), key=lambda x: int(x)):
            info = seconds[sec_key]
            frames = info.get("frames") or []
            lines.append(
                f"  - sec {sec_key}: kept {len(info.get('kept') or [])}/{len(frames) or len(info.get('kept') or [])}"
            )

        # -------- writer / verifier --------
        lines.append("\n## writer — Direct writes")
        fixed_slots = (round_a or {}).get("fixed_slots") or {}
        if fixed_slots:
            decisions = ", ".join(
                f"{memory_type}={str((fixed_slots.get(memory_type) or {}).get('decision') or '?')}"
                for memory_type in ("character", "environment", "noteworthy")
            )
            lines.append(f"- fixed-slot decisions: {decisions}")
            for error in (round_a or {}).get("slot_errors") or []:
                lines.append(f"  - slot normalization warning: {error}")
        raw_writes = (round_a or {}).get("writes") or []
        writer_summary = (log_summary.get("stages") or {}).get("writer") or {}
        lines.append(
            f"- model writes: {len(raw_writes)}  |  "
            f"validated: {writer_summary.get('validated_writes', 0)}  |  "
            f"rejected: {writer_summary.get('rejected_writes', 0)}"
        )
        lines.append(
            f"- generated states: {writer_summary.get('generated_states', len(raw_writes))}  |  "
            f"exact duplicates: {writer_summary.get('exact_duplicates', 0)}"
        )
        for write in raw_writes[:20]:
            if not isinstance(write, dict):
                lines.append(f"  - invalid non-object write: {write!r}")
                continue
            target = write.get("id") or write.get("name") or ""
            lines.append(
                f"  - [{write.get('op', '?')}/{write.get('type', '?')}] "
                f"target={target} evidence_seconds="
                f"{write.get('evidence_seconds') or []}"
            )
        lines.append("\n## Controller — Validate and apply writer writes")
        controller_summary = (
            (log_summary.get("stages") or {}).get("controller") or {}
        )
        lines.append(
            f"- deterministically resolved: "
            f"{controller_summary.get('resolved', 0)}  |  "
            f"applied: {controller_summary.get('applied', len(executed))}  |  "
            f"rejected: {controller_summary.get('rejected', 0)}"
        )

        # -------- retriever --------
        lines.append("\n## retriever — Next-shot reference planning")
        retriever_slots = (retriever_result or {}).get("fixed_slots") or {}
        if retriever_slots:
            decisions = ", ".join(
                f"{memory_type}="
                f"{str((retriever_slots.get(memory_type) or {}).get('decision') or '?')}"
                for memory_type in ("character", "environment", "noteworthy")
            )
            lines.append(f"- fixed-slot decisions: {decisions}")
        patches = (retriever_result or {}).get("applied_updates") or (retriever_result or {}).get("applied_patches") or []
        plan_source = (retriever_result or {}).get("plan_source")
        if plan_source:
            lines.append(f"- plan source: {plan_source}")
        validation_errors = (retriever_result or {}).get("validation_errors") or []
        repair_errors = (retriever_result or {}).get("repair_validation_errors") or []
        fallback_errors = (retriever_result or {}).get("fallback_validation_errors") or []
        if validation_errors:
            lines.append(f"- initial validation errors: {len(validation_errors)}")
        if repair_errors:
            lines.append(f"- repair validation errors: {len(repair_errors)}")
        if fallback_errors:
            lines.append(f"- fallback validation errors: {len(fallback_errors)}")
        lines.append(f"- applied planning updates: {len(patches)}")
        for p in patches[:40]:
            sidx = p.get("shot_idx")
            field = p.get("field")
            val = p.get("value")
            lines.append(
                f"  - shot_{sidx}.{field}: {val}"
            )
        if not patches and retriever_result:
            note = (retriever_result.get("notes") or "")[:200]
            if note:
                lines.append(f"- notes: {note}")

        timings = log_summary.get("timings") or {}
        if timings:
            lines.append("\n## Timing")
            for name in (
                "stage0", "writer", "controller", "verifier",
                "retriever", "total",
            ):
                if name in timings:
                    lines.append(f"- {name}: {timings[name]:.2f}s")

        if log_summary.get("errors"):
            lines.append("\n## Errors")
            for e in log_summary["errors"]:
                lines.append(f"- {e}")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    # Compatibility path used by existing training runtimes. Production uses
    # the exact-state helpers below when the new config switch is enabled.


    def _retriever_memory_entry(
        self,
        memory_type: str,
        target_id: Optional[str],
    ) -> Optional[Any]:
        """Resolve an entry including a just-archived DELETE target."""
        if not target_id:
            return None
        store = {
            "character": self.character_memory,
            "environment": self.environment_memory,
            "noteworthy": self.noteworthy_memory,
        }.get(memory_type, [])
        return next(
            (entry for entry in store if getattr(entry, "entry_id", None) == target_id),
            None,
        )


    def _compact_current_shot_reference_mosaics(
        self,
        state_maps: Dict,
        out_dir: str,
    ) -> List[Tuple[str, str]]:
        """Build compact writer current-shot memory reference mosaics."""
        os.makedirs(out_dir, exist_ok=True)
        out: List[Tuple[str, str]] = []

        def _planned_state_idx(mapping: Dict[str, int], entry: Any) -> Optional[int]:
            for key in self._retriever_key_aliases(entry):
                if key in mapping:
                    try:
                        return int(mapping[key])
                    except (TypeError, ValueError):
                        return None
            return None

        def _nearest_states(entry: Any, planned_idx: Optional[int]) -> List[Any]:
            states = []
            for state in getattr(entry, "states", None) or []:
                if hasattr(state, "portrait_paths"):
                    paths = getattr(state, "portrait_paths", {}) or {}
                    if not any(os.path.exists(p) for p in paths.values()):
                        continue
                elif hasattr(state, "image_path"):
                    path = getattr(state, "image_path", None)
                    if not path or not os.path.exists(path):
                        continue
                states.append(state)
            if planned_idx is None:
                planned_idx = self._retriever_safe_active_state_idx(entry)
            return sorted(
                states,
                key=lambda s: (abs(int(getattr(s, "state_idx", 0)) - planned_idx),
                               int(getattr(s, "state_idx", 0))),
            )[:4]

        def _write_panel(
            kind: str,
            entry: Any,
            labelled_paths: List[Tuple[str, str]],
            panel_name: str,
        ) -> None:
            if not labelled_paths:
                return
            panel_path = os.path.join(out_dir, panel_name)
            paths = [p for p, _ in labelled_paths]
            try:
                create_mosaic_image(
                    paths,
                    panel_path,
                    header_label=f"Compact {kind} Refs",
                )
            except Exception as e:
                logger.warning("Compact current-shot ref mosaic failed: %s", e)
                return
            positions = MOSAIC_POSITION_LABELS[len(labelled_paths)]
            layout = MOSAIC_LAYOUT_DESCRIPTIONS[len(labelled_paths)]
            desc = [
                f"[compact_current_shot_ref:{kind}:{getattr(entry, 'entry_id', '')}] "
                f"{len(labelled_paths)} memory state reference image(s){layout}:"
            ]
            for i, (_, label) in enumerate(labelled_paths):
                desc.append(f"  - {positions[i]}: {label}")
            out.append((panel_path, "\n".join(desc)))

        def _compact_state_text(kind: str, state: Any) -> str:
            text = getattr(state, "state_description", "") or getattr(state, "state_label", "")
            return " ".join(str(text or "").split())

        def _state_label_suffix(kind: str, entry: Any, state: Any, planned_idx: Optional[int]) -> str:
            state_idx = int(getattr(state, "state_idx", 0))
            planned = planned_idx is not None and state_idx == planned_idx
            parts = [
                f"state_idx={state_idx}",
                f"planned_for_current_shot={str(planned).lower()}",
            ]
            state_text = _compact_state_text(kind, state)
            if state_text:
                parts.append(f"state_text={state_text!r}")
            return " ".join(parts)

        char_idxs = {
            int(i) for i in state_maps.get("visible_character_idxs", [])
            if isinstance(i, int) or (isinstance(i, str) and str(i).isdigit())
        }
        char_map = state_maps.get("character_state_map") or {}
        for entry in self.character_memory:
            if entry.status != "active" or entry.character_idx not in char_idxs:
                continue
            planned_idx = _planned_state_idx(char_map, entry)
            labelled: List[Tuple[str, str]] = []
            for state in _nearest_states(entry, planned_idx):
                paths = getattr(state, "portrait_paths", {}) or {}
                path = paths.get("front")
                if not path or not os.path.exists(path):
                    continue
                labelled.append((
                    path,
                    f"[mem:character:{entry.entry_id}:state{state.state_idx}:v{state.version}:front] "
                    f"idx={entry.character_idx} identifier={entry.identifier} "
                    f"{_state_label_suffix('character', entry, state, planned_idx)}",
                ))
            _write_panel(
                "character",
                entry,
                labelled,
                f"current_character_{entry.character_idx:03d}.png",
            )

        try:
            env_idx = int(state_maps.get("environment_index"))
        except (TypeError, ValueError):
            env_idx = None
        env_map = state_maps.get("env_state_map") or {}
        for entry in self.environment_memory:
            if entry.status != "active" or entry.environment_idx != env_idx:
                continue
            planned_idx = _planned_state_idx(env_map, entry)
            labelled = []
            for state in _nearest_states(entry, planned_idx):
                path = getattr(state, "image_path", None)
                if not path or not os.path.exists(path):
                    continue
                labelled.append((
                    path,
                    f"[mem:environment:{entry.entry_id}:state{state.state_idx}:v{state.version}] "
                    f"idx={entry.environment_idx} identifier={entry.identifier} "
                    f"{_state_label_suffix('environment', entry, state, planned_idx)}",
                ))
            _write_panel(
                "environment",
                entry,
                labelled,
                f"current_environment_{entry.environment_idx:03d}.png",
            )

        note_idxs = {
            int(i) for i in state_maps.get("noteworthy_idxs", [])
            if isinstance(i, int) or (isinstance(i, str) and str(i).isdigit())
        }
        note_map = state_maps.get("noteworthy_state_map") or {}
        for entry in self.noteworthy_memory:
            if entry.status != "active" or getattr(entry, "noteworthy_idx", -1) not in note_idxs:
                continue
            planned_idx = _planned_state_idx(note_map, entry)
            labelled = []
            for state in _nearest_states(entry, planned_idx):
                path = getattr(state, "image_path", None)
                if not path or not os.path.exists(path):
                    continue
                labelled.append((
                    path,
                    f"[mem:noteworthy:{entry.entry_id}:state{state.state_idx}:v{state.version}] "
                    f"idx={getattr(entry, 'noteworthy_idx', -1)} name={entry.name} "
                    f"{_state_label_suffix('noteworthy', entry, state, planned_idx)}",
                ))
            _write_panel(
                "noteworthy",
                entry,
                labelled,
                f"current_noteworthy_{getattr(entry, 'noteworthy_idx', -1):03d}.png",
            )

        return out

    @record_memory_calls
    async def _process_shot(
        self,
        video_path: str,
        shot_description: ShotDescription,
        shot_descriptions: List[ShotBriefDescription],
        style: str = "",
        characters: Optional[List[CharacterInScene]] = None,
        environments: Optional[List[EnvironmentInScene]] = None,
        causal_context_shot_descriptions: Optional[
            List[ShotBriefDescription]
        ] = None,
        causal_next_shot_visual_desc: Optional[str] = None,
    ) -> MemoryControllerResponse:
        """Run the configured memory-update profile and plan the next shot."""
        process_start = time.time()
        stage_timings: Dict[str, float] = {}

        def _finish_stage(name: str, start: float) -> None:
            stage_timings[name] = round(time.time() - start, 2)

        shot_idx = getattr(shot_description, "idx", 0)
        shot_mem_dir = os.path.join(self.working_dir, "shots", str(shot_idx), "memory")

        # Resume only from an explicit completion marker paired with the registry
        # snapshot captured at the end of that shot. The marker alone only says
        # "memory processing finished"; it is not enough to reconstruct the
        # correct per-shot registry state after an interrupted run.
        trace_path = os.path.join(shot_mem_dir, "memory_trace.md")
        complete_path = self._memory_complete_path(shot_mem_dir)
        if os.path.exists(complete_path):
            if self._restore_registry_snapshot(shot_mem_dir):
                logger.info("Shot %d agentic memory already processed; skipping.", shot_idx)
                self._replay_cached_storyboard_sync(shot_mem_dir, shot_idx, shot_descriptions)
                try:
                    self._sync_active_state_idx_after_retriever(shot_idx, shot_descriptions)
                    self._save_all()
                except Exception as e:
                    logger.warning("cached active_state_idx sync failed: %s", e)
                return MemoryControllerResponse(
                    actions=[],
                    observation_log=f"shot {shot_idx} skipped (memory_complete.json and registry snapshot exist)",
                    timings={"total": 0.0},
                )
            logger.warning(
                "Shot %d has memory_complete.json but no usable registry snapshot; "
                "rerunning agentic memory instead of using cached completion.",
                shot_idx,
            )

        mosaics_dir = os.path.join(shot_mem_dir, "mosaics")
        writer_calls_dir = os.path.join(shot_mem_dir, "writer_calls")
        verifier_dir = os.path.join(shot_mem_dir, "verifier_verify")
        stage_dirs = [shot_mem_dir, mosaics_dir, writer_calls_dir, verifier_dir]
        for d in stage_dirs:
            os.makedirs(d, exist_ok=True)

        log_summary = {
            "shot_idx": shot_idx,
            "stages": {},
            "errors": [],
        }
        memory_text = self._build_memory_text()
        context_shot_descriptions = (
            causal_context_shot_descriptions or shot_descriptions
        )
        story_visual_context = self._build_current_story_visual_context(
            context_shot_descriptions,
            shot_idx,
            causal_next_shot_available=(
                causal_next_shot_visual_desc is not None
            ),
        )
        state_maps = self._build_current_shot_state_maps(shot_description)

        # -------- Compact memory gate: skip sampling through verification when clearly unnecessary --------
        stage_start = time.time()
        compact_gate = await self.controller.compact_memory_gate(
            shot_idx=shot_idx,
            shot_visual_desc=(getattr(shot_description, "visual_desc", "") or ""),
            state_maps=state_maps,
            memory_text=memory_text,
            story_visual_context=story_visual_context,
        )
        try:
            with open(os.path.join(shot_mem_dir, "memory_gate.json"), "w", encoding="utf-8") as f:
                json.dump(compact_gate, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
        should_run_memory_update = bool(
            (compact_gate or {}).get("should_run_memory_update", True)
        )
        log_summary["stages"]["memory_gate"] = {
            "should_run_memory_update": should_run_memory_update,
        }
        _finish_stage("memory_gate", stage_start)

        if not should_run_memory_update:
            skipped_reason = (
                (compact_gate or {}).get("reason")
                or "compact memory gate skipped sampling through verification"
            )
            self._save_training_memory_snapshot(shot_idx=shot_idx, stage="writer")
            self._save_training_memory_snapshot(shot_idx=shot_idx, stage="verifier")
            if self.save_training_data:
                for skipped_stage in ("writer", "verifier"):
                    self._write_json_atomic(
                        os.path.join(
                            self._training_data_root(shot_idx),
                            skipped_stage,
                            "skipped.json",
                        ),
                        {
                            "schema_version": 1,
                            "shot_idx": shot_idx,
                            "stage": skipped_stage,
                            "skipped": True,
                            "reason": skipped_reason,
                            "memory_gate": compact_gate,
                        },
                    )
            with open(os.path.join(shot_mem_dir, "writer_scan.json"), "w", encoding="utf-8") as f:
                writer_skip_duplicate_stats = {
                    "schema_version": 1,
                    "comparison": self._writer_duplicate_comparison(),
                    "exact_duplicate_guard_enabled": True,
                    "generated_state_count": 0,
                    "exact_duplicate_state_count": 0,
                    "exact_duplicate_rate": 0.0,
                    "post_verifier_exact_duplicate_state_count": 0,
                    "blocked_exact_duplicate_state_count": 0,
                    "duplicate_records": [],
                    "skipped": True,
                }
                writer_skip_payload = {
                    "schema_version": 2,
                    "writes": [],
                    "round_a": {"skipped": True, "reason": skipped_reason},
                    "duplicate_stats": writer_skip_duplicate_stats,
                }
                json.dump(writer_skip_payload, f, ensure_ascii=False, indent=2)
            with open(os.path.join(shot_mem_dir, "executed_actions.json"), "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            with open(os.path.join(shot_mem_dir, "verifier_rejects.json"), "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=2)
            self._write_writer_duplicate_stats(
                shot_mem_dir=shot_mem_dir,
                shot_idx=shot_idx,
                stats=writer_skip_duplicate_stats,
            )

            stage_start = time.time()
            has_next_shot = shot_idx + 1 < len(shot_descriptions)
            retriever_result: Dict = {}
            self._save_training_memory_snapshot(shot_idx=shot_idx, stage="retriever")
            retriever_captures: Dict[str, Dict[str, Any]] = {}
            if has_next_shot:
                retriever_result = await self._retriever_plan_next_shot_direct(
                    shot_idx=shot_idx,
                    shot_descriptions=shot_descriptions,
                    executed_actions=[],
                    training_captures=retriever_captures,
                )
                next_plan = (retriever_result or {}).get("next_shot_plan") or {}
                applied_patches = self._apply_next_shot_plan(
                    shot_descriptions,
                    next_plan,
                    current_shot_idx=shot_idx,
                )
                retriever_result["applied_updates"] = applied_patches
                if applied_patches:
                    try:
                        self._persist_storyboard_snapshot(shot_descriptions, shot_idx)
                    except Exception as e:
                        logger.warning("storyboard persist failed: %s", e)
                self._save_retriever_audit(
                    shot_idx=shot_idx,
                    captures=retriever_captures,
                    validated_retriever_result=retriever_result,
                )
                for capture_name, capture in retriever_captures.items():
                    self._save_training_call(
                        shot_idx=shot_idx,
                        stage="retriever",
                        call_name=capture_name,
                        capture=capture,
                        metadata={"validated_retriever_result": retriever_result},
                    )
            elif self.save_training_data:
                self._write_json_atomic(
                    os.path.join(
                        self._training_data_root(shot_idx),
                        "retriever",
                        "skipped.json",
                    ),
                    {
                        "schema_version": 1,
                        "shot_idx": shot_idx,
                        "stage": "retriever",
                        "skipped": True,
                        "reason": "last_shot_has_no_next_shot_to_plan",
                    },
                )
            with open(os.path.join(shot_mem_dir, "storyboard_sync.json"), "w", encoding="utf-8") as f:
                json.dump(retriever_result, f, ensure_ascii=False, indent=2)
            log_summary["stages"]["retriever"] = {
                "applied_updates": len((retriever_result or {}).get("applied_updates") or []),
            }
            try:
                self._sync_active_state_idx_after_retriever(shot_idx, shot_descriptions)
            except Exception as e:
                logger.warning("active_state_idx sync failed: %s", e)
            _finish_stage("retriever", stage_start)
            stage_timings["total"] = round(time.time() - process_start, 2)
            log_summary["timings"] = dict(stage_timings)
            log_summary["stages"]["compact_skip"] = {"reason": skipped_reason}

            trace_path = os.path.join(shot_mem_dir, "memory_trace.md")
            self._write_memory_trace(
                out_path=trace_path,
                shot_idx=shot_idx,
                sampling_report={"seconds": {}, "skipped": True, "reason": skipped_reason},
                mosaic_paths={},
                round_a={"skipped": True, "reason": skipped_reason},
                proposals=[],
                verify_results=[],
                executed=[],
                retriever_result=retriever_result,
                log_summary=log_summary,
            )
            self._save_all()
            self._write_training_manifest(shot_idx)
            self._write_memory_complete_marker(shot_mem_dir, shot_idx, trace_path)

            return MemoryControllerResponse(
                actions=[],
                observation_log=(
                    f"shot {shot_idx}: compact memory gate skipped "
                    "sampling through verification; "
                    f"{log_summary['stages'].get('retriever', {}).get('applied_updates', 0)} "
                    "next-shot planning updates."
                ),
                timings=stage_timings,
            )

        # -------- Stage 0: sample frames + build mosaics --------
        stage_start = time.time()
        # Sampled source frames are only needed while memory writes are running.
        # Do not persist shots/*/memory/frames; that directory is a large
        # post-run debug cache.
        frames_tmp = tempfile.TemporaryDirectory(prefix=f"lvg_memory_shot{shot_idx}_frames_")
        frames_dir = frames_tmp.name
        try:
            per_second, fps, duration = harvest_per_second_frames(video_path, frames_dir)
        except Exception as e:
            frames_tmp.cleanup()
            logger.error("Stage 0 harvest failed: %s", e)
            return MemoryControllerResponse(actions=[],
                                            observation_log=f"Stage 0 harvest failed: {e}",
                                            timings={
                                                "stage0": round(time.time() - stage_start, 2),
                                                "total": round(time.time() - process_start, 2),
                                            })
        sampling_report: Dict = {"fps": fps, "duration": duration, "seconds": {}}
        kept_per_second: Dict[int, List[str]] = {}
        for sec, paths in per_second.items():
            if not paths:
                sampling_report["seconds"][str(sec)] = {"kept": [], "notes": "no-frames"}
                continue
            kept = list(paths)
            sampling_report["seconds"][str(sec)] = {
                "frames": [{"path": p} for p in kept],
                "kept": kept,
            }
            kept_per_second[sec] = kept

        # Build per-second mosaics directly from sampled frames.
        mosaic_paths: Dict[int, str] = {}
        for sec, kept in kept_per_second.items():
            if not kept:
                continue
            out_path = os.path.join(mosaics_dir, f"sec{sec:02d}.png")
            try:
                build_second_mosaic(kept, out_path)
                mosaic_paths[sec] = out_path
            except Exception as e:
                logger.warning("Mosaic build sec%d failed: %s", sec, e)

        with open(os.path.join(shot_mem_dir, "stage0_sampling.json"), "w", encoding="utf-8") as f:
            json.dump(sampling_report, f, ensure_ascii=False, indent=2)
        log_summary["stages"]["stage0"] = {
            "seconds": len(per_second),
            "mosaics": len(mosaic_paths),
        }
        _finish_stage("stage0", stage_start)

        # -------- writer: produce fixed-slot updates --------
        stage_start = time.time()
        self._save_training_memory_snapshot(shot_idx=shot_idx, stage="writer")
        story_visual_context = self._build_current_story_visual_context(
            context_shot_descriptions,
            shot_idx,
            causal_next_shot_available=(
                causal_next_shot_visual_desc is not None
            ),
        )
        long_shot_context = self._is_long_shot_description(shot_description)
        current_shot_context = {
            "idx": getattr(shot_description, "idx", shot_idx),
            "duration_sec": int(getattr(shot_description, "duration_sec", 5) or 5),
            "source_clip_indices": list(getattr(shot_description, "source_clip_indices", []) or []),
            "source_time_segments": list(getattr(shot_description, "source_time_segments", []) or []),
            "visual_desc": getattr(shot_description, "visual_desc", "") or "",
            "first_frame_desc": getattr(shot_description, "first_frame_desc", "") or "",
            "motion_desc": getattr(shot_description, "motion_desc", "") or "",
        }
        if self.interactive_benchmark_generation:
            current_shot_context["user_edits"] = (
                self._interactive_edits_for_shot(shot_idx)
            )
        long_shot_reason = getattr(shot_description, "long_shot_reason", None)
        if long_shot_reason:
            current_shot_context["long_shot_reason"] = long_shot_reason
        planned_future_noteworthy_text = self._build_planned_future_noteworthy_text(shot_idx)
        state_maps = self._build_current_shot_state_maps(shot_description)
        direct_writer_input = (
            self._build_trainable_slim_direct_writer_input(
                shot_description=shot_description,
                shot_descriptions=shot_descriptions,
                state_maps=state_maps,
                causal_next_shot_visual_desc=(
                    causal_next_shot_visual_desc
                ),
            )
        )
        sorted_mosaics = [mosaic_paths[s] for s in sorted(mosaic_paths.keys())]
        current_shot_memory_ref_mosaics = self._compact_current_shot_reference_mosaics(
            state_maps,
            out_dir=os.path.join(shot_mem_dir, "current_shot_memory_refs"),
        )

        raw_writes: List[Any] = []
        round_a: Dict = {}
        round_a_capture: Dict[str, Any] = {}
        try:
            round_a = await self.controller.writer_scan(
                mosaic_paths=sorted_mosaics,
                current_shot_context=current_shot_context,
                compact_mode=True,
                current_shot_memory_ref_mosaics=current_shot_memory_ref_mosaics,
                structured_state_features=self.enable_structured_state_features,
                full_dictionary_tracking=self.enable_full_dictionary_tracking,
                long_shot_context=long_shot_context,
                direct_input=direct_writer_input,
                capture_input=round_a_capture if self.save_training_data else None,
            )
            raw_writes = list(round_a.get("writes") or [])
        except Exception as e:
            logger.warning("writer round A failed: %s", e)
            log_summary["errors"].append(f"writerA:{e}")
        self._save_training_call(
            shot_idx=shot_idx,
            stage="writer",
            call_name="round_a",
            capture=round_a_capture,
            metadata={
                "round_label": "A",
                "schema_version": 3,
                "output_contract": "fixed_three_slots_v1",
            },
        )
        try:
            with open(os.path.join(writer_calls_dir, "roundA.json"), "w", encoding="utf-8") as f:
                json.dump(round_a, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


        writer_duplicate_stats: Dict[str, Any] = {
            "schema_version": 1,
            "comparison": self._writer_duplicate_comparison(),
            "exact_duplicate_guard_enabled": True,
            "generated_state_count": len(raw_writes),
            "exact_duplicate_state_count": 0,
            "exact_duplicate_rate": 0.0,
            "post_verifier_exact_duplicate_state_count": 0,
            "blocked_exact_duplicate_state_count": 0,
            "duplicate_records": [],
        }

        with open(os.path.join(shot_mem_dir, "writer_scan.json"), "w", encoding="utf-8") as f:
            writer_scan_payload = {
                "schema_version": 2,
                "writes": raw_writes,
                "round_a": round_a,
                "duplicate_stats": writer_duplicate_stats,
            }
            json.dump(writer_scan_payload, f, ensure_ascii=False, indent=2)

        direct_writer_elapsed = round(time.time() - stage_start, 2)
        controller_start = time.time()
        controller_result = self._validate_writer_writes(
            raw_writes=raw_writes,
            state_maps=state_maps,
            duration_sec=int(getattr(shot_description, "duration_sec", 5) or 5),
        )
        proposals = self._writer_verification_proposals(controller_result["work_items"])
        direct_controller_elapsed = round(
            time.time() - controller_start,
            2,
        )
        direct_validated_writes = controller_result["validated_writes"]
        direct_controller_resolutions = controller_result[
            "controller_resolutions"
        ]
        direct_rejected_writes = controller_result["rejected_writes"]
        writer_duplicate_stats = controller_result["duplicate_stats"]
        writer_scan_payload["duplicate_stats"] = writer_duplicate_stats
        self._write_json_atomic(
            os.path.join(shot_mem_dir, "writer_scan.json"),
            writer_scan_payload,
        )
        if self.save_training_data:
            self._write_json_atomic(
                os.path.join(
                    self._training_data_root(shot_idx),
                    "writer",
                    "postprocessed_output.json",
                ),
                (
                    {
                        "schema_version": 2,
                        "shot_idx": shot_idx,
                        "raw_writes": raw_writes,
                        "validated_writes": direct_validated_writes,
                        "controller_resolutions": direct_controller_resolutions,
                        "rejected_writes": direct_rejected_writes,
                        "duplicate_stats": writer_duplicate_stats,
                        "round_used": "A",
                    }
                ),
            )

        log_summary["stages"]["writer"] = {
            "raw_writes": len(raw_writes),
            "validated_writes": len(direct_validated_writes),
            "rejected_writes": len(direct_rejected_writes),
            "generated_states": writer_duplicate_stats[
                "generated_state_count"
            ],
            "exact_duplicates": writer_duplicate_stats[
                "exact_duplicate_state_count"
            ],
        }
        log_summary["stages"]["controller"] = {
            "resolved": len(direct_controller_resolutions),
            "applied": 0,
            "rejected": len(direct_rejected_writes),
            "queued_for_verifier": len(proposals),
        }
        stage_timings["writer"] = direct_writer_elapsed
        stage_timings["controller"] = direct_controller_elapsed

        # Verify each validated writer proposal before applying its final action.
        stage_start = time.time()
        self._save_training_memory_snapshot(shot_idx=shot_idx, stage="verifier")
        verify_sem = asyncio.Semaphore(4)
        verifier_captures: List[Dict[str, Any]] = [dict() for _ in proposals]

        async def _verify_one(idx: int, prop: Dict):
            src_paths = _proposal_source_frames(prop, kept_per_second)[-6:]
            mem_imgs = self._ref_images_for_verify(
                target_memory_type=prop.get("memory_type", ""),
                target_id=prop.get("target_id"),
                target_state_idx=prop.get("target_state_idx"),
            )
            async with verify_sem:
                try:
                    return await self.controller.verifier_verify(
                        shot_idx=shot_idx, proposal=prop,
                        source_frame_paths=src_paths,
                        memory_ref_images=mem_imgs,
                        story_visual_context=story_visual_context,
                        planned_future_noteworthy_text=planned_future_noteworthy_text,
                        structured_state_features=self.enable_structured_state_features,
                        full_dictionary_tracking=self.enable_full_dictionary_tracking,
                        long_shot_context=long_shot_context,
                        capture_input=(
                            verifier_captures[idx] if self.save_training_data else None
                        ),
                    )
                except Exception as e:
                    logger.warning("verifier verify p%d failed: %s", idx, e)
                    return {"verdict": "REJECT", "reason": f"verify error: {e}",
                            "final_action": {"action_type": "NONE",
                                              "memory_type": prop.get("memory_type", "")}}

        verify_results: List[Dict] = []
        if proposals:
            verify_results = await asyncio.gather(
                *[_verify_one(i, p) for i, p in enumerate(proposals)],
                return_exceptions=False,
            )
        for i, vr in enumerate(verify_results):
            self._save_training_call(
                shot_idx=shot_idx,
                stage="verifier",
                call_name=f"proposal_{i:03d}",
                capture=verifier_captures[i],
                metadata={
                    "proposal_index": i,
                    "proposal_id": proposals[i].get("id") if i < len(proposals) else None,
                },
            )
            try:
                with open(os.path.join(verifier_dir, f"p{i}.json"), "w", encoding="utf-8") as f:
                    json.dump({"proposal": proposals[i], "verify": vr},
                              f, ensure_ascii=False, indent=2)
            except Exception:
                pass
        log_summary["stages"]["verifier"] = {
            "verified": len(verify_results),
            "approved": sum(
                1 for r in verify_results
                if (r or {}).get("verdict") in ("APPROVE", "MODIFY")
            ),
        }

        # -------- Apply final actions --------
        executed: List[Dict] = []
        rejected_log: List[Dict] = list(direct_rejected_writes)

        def _execution_priority(item: Tuple[int, Dict]) -> Tuple[int, int]:
            idx, vr_item = item
            fa_item = (vr_item or {}).get("final_action") or {}
            mtype = str(fa_item.get("memory_type") or "").lower()
            order = {
                "character": 0,
                "environment": 1,
                "noteworthy": 2,
                "style": 3,
            }.get(mtype, 4)
            return order, idx

        for i, vr in sorted(enumerate(verify_results), key=_execution_priority):
            verdict = (vr or {}).get("verdict", "REJECT").upper()
            if verdict not in ("APPROVE", "MODIFY"):
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (vr or {}).get("reason", ""),
                    "proposal": proposals[i] if i < len(proposals) else {},
                    "final_action": (vr or {}).get("final_action"),
                })
                continue
            fa = (vr or {}).get("final_action") or {}
            prop = proposals[i] if i < len(proposals) else {}
            fa, validation_note = self._normalize_verifier_final_action(prop, fa)
            if fa is None:
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": f"approved-but-rejected: {validation_note}",
                    "proposal": prop,
                    "final_action": (vr or {}).get("final_action"),
                })
                continue
            if (
                fa.get("action_type") not in {"ADD", "UPDATE", "NONE"}
                or fa.get("memory_type")
                not in {"character", "environment", "noteworthy"}
                or fa.get("memory_type") != prop.get("memory_type")
            ):
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        "approved-but-rejected: fixed-slot verifier may only "
                        "produce character/environment/noteworthy ADD, UPDATE, "
                        "or NONE actions and must preserve the writer category"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                })
                continue
            if (
                fa.get("action_type") in {"ADD", "UPDATE"}
                and not str(fa.get("proposed_text") or "").strip()
            ):
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        "approved-but-rejected: fixed-slot verifier ADD/UPDATE "
                        "requires non-empty proposed_text"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                })
                continue
            if (
                fa.get("action_type") == "ADD"
                and not str(fa.get("target_name") or "").strip()
            ):
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        "approved-but-rejected: fixed-slot verifier ADD "
                        "requires target_name"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                })
                continue
            old_target_ref_images = self._ref_images_for_verify(
                target_memory_type=fa.get("memory_type", ""),
                target_id=fa.get("target_id"),
                target_state_idx=fa.get("target_state_idx"),
            )
            src_paths = [
                path for path in _proposal_source_frames(prop, kept_per_second)
                if os.path.exists(path)
            ]

            # Pre-apply guard: if this action needs a source frame but we
            # could not resolve any, route it to the reject log instead of
            # calling the handler (which would silently return ok=False and
            # pollute executed_actions.json with skipped entries).
            fa_atype = (fa.get("action_type") or "").upper()
            if fa_atype == "NONE":
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        "no-op: final_action action_type=NONE; no memory "
                        "registry write was performed"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                })
                continue
            if fa_atype == "ADD" and fa.get("target_id") is not None:
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        "approved-but-skipped: ADD with a non-null target_id "
                        "is invalid; existing entries must be updated with "
                        "action_type=UPDATE"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                })
                continue
            needs_src = fa_atype in ("ADD", "UPDATE")
            if needs_src and not src_paths:
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        "approved-but-skipped: no source frame could be "
                        "resolved from supporting_seconds; downgraded to REJECT"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                })
                continue


            summary = await self._apply_action(
                final_action=fa, source_frame_paths=src_paths,
                shot_idx=shot_idx, style=style,
            )
            # Second-tier guard: if the handler itself reports ok=False
            # (its own no-source-frame defence triggered, or another
            # failure), route the entry to the reject log instead of
            # executed_actions.json.
            if not summary.get("ok"):
                if summary.get("duplicate_state"):
                    duplicate_record = {
                        "source_index": i,
                        "phase": "post_verifier_final_action",
                        **copy.deepcopy(summary.get("duplicate_match") or {}),
                    }
                    writer_duplicate_stats[
                        "post_verifier_exact_duplicate_state_count"
                    ] = int(
                        writer_duplicate_stats.get(
                            "post_verifier_exact_duplicate_state_count"
                        )
                        or 0
                    ) + 1
                    writer_duplicate_stats[
                        "blocked_exact_duplicate_state_count"
                    ] = int(
                        writer_duplicate_stats.get(
                            "blocked_exact_duplicate_state_count"
                        )
                        or 0
                    ) + 1
                    writer_duplicate_stats.setdefault(
                        "duplicate_records", []
                    ).append(duplicate_record)
                rejected_log.append({
                    "index": i,
                    "verdict": verdict,
                    "reason": (
                        f"handler-skipped: {summary.get('note') or 'ok=False'}"
                    ),
                    "proposal": prop,
                    "final_action": fa,
                    "handler_result": summary,
                })
                continue


            executed.append({
                "index": i,
                "verdict": verdict,
                "final_action": fa,
                "final_action_validation": validation_note,
                "result": summary,
                "source_frame_paths": src_paths[-6:],
                "old_target_ref_images": old_target_ref_images[:4],
            })

        with open(os.path.join(shot_mem_dir, "executed_actions.json"), "w", encoding="utf-8") as f:
            json.dump(executed, f, ensure_ascii=False, indent=2)
        with open(os.path.join(shot_mem_dir, "verifier_rejects.json"), "w", encoding="utf-8") as f:
            json.dump(rejected_log, f, ensure_ascii=False, indent=2)
        self._write_writer_duplicate_stats(
            shot_mem_dir=shot_mem_dir,
            shot_idx=shot_idx,
            stats=writer_duplicate_stats,
        )
        if self.save_training_data:
            self._write_json_atomic(
                os.path.join(
                    self._training_data_root(shot_idx),
                    "verifier",
                    "execution_outcomes.json",
                ),
                {
                    "schema_version": 3,
                    "shot_idx": shot_idx,
                    "writer_duplicate_stats": writer_duplicate_stats,
                    "validated_writes": direct_validated_writes,
                    "controller_resolutions": direct_controller_resolutions,
                    "verify_results": verify_results,
                    "executed_actions": executed,
                    "rejected_actions": rejected_log,
                },
            )
        _finish_stage("verifier", stage_start)

        # -------- retriever: storyboard sync --------
        stage_start = time.time()
        material_executed = [
            e for e in executed
            if e.get("result", {}).get("ok")
            and ((e.get("final_action") or {}).get("action_type") or "").upper()
            in ("ADD", "UPDATE", "DELETE")
        ]
        has_next_shot = shot_idx + 1 < len(shot_descriptions)
        retriever_result: Dict = {}
        self._save_training_memory_snapshot(shot_idx=shot_idx, stage="retriever")
        retriever_captures: Dict[str, Dict[str, Any]] = {}
        if has_next_shot:
            retriever_result = await self._retriever_plan_next_shot_direct(
                shot_idx=shot_idx,
                shot_descriptions=shot_descriptions,
                executed_actions=material_executed,
                training_captures=retriever_captures,
            )
            next_plan = (retriever_result or {}).get("next_shot_plan") or {}
            applied_patches = self._apply_next_shot_plan(
                shot_descriptions,
                next_plan,
                current_shot_idx=shot_idx,
            )
            retriever_result["applied_updates"] = applied_patches

            if applied_patches:
                try:
                    self._persist_storyboard_snapshot(shot_descriptions, shot_idx)
                except Exception as e:
                    logger.warning("storyboard persist failed: %s", e)
            self._save_retriever_audit(
                shot_idx=shot_idx,
                captures=retriever_captures,
                validated_retriever_result=retriever_result,
            )
            for capture_name, capture in retriever_captures.items():
                self._save_training_call(
                    shot_idx=shot_idx,
                    stage="retriever",
                    call_name=capture_name,
                    capture=capture,
                    metadata={"validated_retriever_result": retriever_result},
                )
        elif self.save_training_data:
            self._write_json_atomic(
                os.path.join(
                    self._training_data_root(shot_idx), "retriever", "skipped.json",
                ),
                {
                    "schema_version": 1,
                    "shot_idx": shot_idx,
                    "skipped": True,
                    "reason": "last_shot_has_no_next_shot_to_plan",
                },
            )
        with open(os.path.join(shot_mem_dir, "storyboard_sync.json"), "w", encoding="utf-8") as f:
            json.dump(retriever_result, f, ensure_ascii=False, indent=2)
        log_summary["stages"]["retriever"] = {
            "applied_updates": len((retriever_result or {}).get("applied_updates") or []),
        }

        # After retriever planning lands, sync active_state_idx (the query-time fallback
        # pointer) from the planned target shot maps. Handlers never write it directly \u2014
        # state_map is the authoritative source of "where is this entity?".
        try:
            self._sync_active_state_idx_after_retriever(shot_idx, shot_descriptions)
        except Exception as e:
            logger.warning("active_state_idx sync failed: %s", e)
        _finish_stage("retriever", stage_start)
        stage_timings["total"] = round(time.time() - process_start, 2)
        log_summary["timings"] = dict(stage_timings)

        # Persist trace and stores, then write the completion marker last.
        trace_path = os.path.join(shot_mem_dir, "memory_trace.md")
        self._write_memory_trace(
            out_path=trace_path,
            shot_idx=shot_idx,
            sampling_report=sampling_report,
            mosaic_paths=mosaic_paths,
            round_a=round_a,
            proposals=proposals, verify_results=verify_results,
            executed=executed, retriever_result=retriever_result,
            log_summary=log_summary,
        )
        self._save_all()
        self._write_training_manifest(shot_idx)
        self._write_memory_complete_marker(shot_mem_dir, shot_idx, trace_path)
        frames_tmp.cleanup()

        # -------- Build MemoryControllerResponse for pipeline consumer --------
        from interfaces.agentic_memory import MemoryAction

        response_actions: List[MemoryAction] = []
        for e in executed:
            fa = e.get("final_action") or {}
            if not fa:
                continue
            atype = fa.get("action_type", "NONE")
            mtype = fa.get("memory_type", "character")
            if atype not in ("ADD", "UPDATE", "DELETE", "NONE"):
                atype = "NONE"
            if mtype not in ("character", "environment", "style", "noteworthy"):
                mtype = "noteworthy"
            try:
                response_actions.append(MemoryAction(
                    action_type=atype, memory_type=mtype,
                    target_id=fa.get("target_id"),
                    target_name=fa.get("target_name"),
                    details=fa,
                    source_frame_indices=[],
                    reasoning=str(fa.get("reason", "") or fa.get("reasoning", "")),
                ))
            except Exception:
                continue

        return MemoryControllerResponse(
            actions=response_actions,
            observation_log=(
                f"shot {shot_idx}: {len(direct_validated_writes)} validated writes, "
                f"{sum(1 for e in executed if e.get('result', {}).get('ok'))} applied, "
                f"{log_summary['stages'].get('retriever', {}).get('applied_updates', 0)} next-shot planning updates."
            ),
            timings=stage_timings,
        )
