import os
import shutil
import json
import hashlib
import logging
import asyncio
import time
import re
from typing import Any, Optional, Dict, List, Tuple, Literal
from PIL import Image
from agents import (
    CharacterExtractor,
    CharacterPortraitsGenerator,
    EnvironmentExtractor,
    EnvironmentImageGenerator,
    NoteworthyExtractor,
    NoteworthyImageGenerator,
    ReferenceImageSelector,
    StoryboardArtist,
    VideoPromptSafetyRewriter,
)
from agentic_memory import AgenticMemoryManager
import yaml
from interfaces import *
from langchain.chat_models import init_chat_model
from utils.timer import Timer
from utils.rate_limiter import RateLimiter
from utils.role_names import role_fields
from utils.pipeline_logger import PipelineTimer, setup_file_logger
from utils.video import VideoValidationError, concatenate_videos_with_ffmpeg, validate_video_file
from utils.video_prompt import build_video_prompt, read_repeat_interactive_edits
from utils.video_timing import normalize_shot_duration
from agentic_memory.utils import is_planned_future_noteworthy
from agentic_memory.scope_classifier import classify_noteworthy_scope_llm
from agentic_memory.prompt_profiles import (
    normalize_memory_update_pipeline,
)
from pipelines.shot_resume import (
    quarantine_incomplete_suffix,
    prepare_resume_checkpoint,
    require_safe_retry_state,
    write_resume_checkpoint,
)
import importlib


class EvoMAGenerationPipeline:
    DECOMPOSITION_PROMPT_VERSION = "i2v_first_frame_planned_memory_v3"
    LONG_SHOT_DECOMPOSITION_PROMPT_VERSION = "i2v_first_frame_planned_memory_long_shot_v3"

    def __init__(
        self,
        chat_model: str,
        image_generator,
        video_generator,
        working_dir: str,
        agentic_memory_config: Optional[Dict] = None,
        agentic_memory_chat_model=None,
        agentic_memory_writer_chat_model=None,
        agentic_memory_verifier_chat_model=None,
        agentic_memory_retriever_chat_model=None,
        interactive_benchmark_generation: bool = False,
        *,
        repeat_interactive_edits_in_video_prompt: bool,
    ):

        if not isinstance(repeat_interactive_edits_in_video_prompt, bool):
            raise ValueError("repeat_interactive_edits_in_video_prompt must be a boolean")
        self.repeat_interactive_edits_in_video_prompt = repeat_interactive_edits_in_video_prompt
        self.chat_model = chat_model
        self.character_portrait_events = {}
        self.environment_image_events = {}
        self.shot_desc_events = {}
        self.frame_events = {}
        self.agentic_memory_events = {}
        self.agentic_memory_chat_model = agentic_memory_chat_model or chat_model
        self.agentic_memory_writer_chat_model = agentic_memory_writer_chat_model
        self.agentic_memory_verifier_chat_model = agentic_memory_verifier_chat_model
        self.agentic_memory_retriever_chat_model = agentic_memory_retriever_chat_model
        self.image_generator = image_generator
        self.video_generator = video_generator
        self.agentic_memory_config = role_fields(agentic_memory_config or {})
        normalize_memory_update_pipeline(
            self.agentic_memory_config.get(
                "memory_update_pipeline",
                None,
            )
        )
        self.interactive_benchmark_generation = bool(interactive_benchmark_generation)
        self._interactive_edits_by_shot_idx: Dict[int, List[Dict[str, Any]]] = {}
        self.save_agentic_memory_training_data = bool(
            self.agentic_memory_config.get("save_training_data", True)
        )
        structured = self.agentic_memory_config.get("enable_structured_state_features", False)
        if isinstance(structured, dict):
            self.enable_structured_state_features = bool(structured.get("enabled", False))
            self.enable_full_dictionary_tracking = (
                not self.enable_structured_state_features
                or bool(structured.get("enable_full_dictionary_tracking", True))
            )
        else:
            self.enable_structured_state_features = bool(structured)
            self.enable_full_dictionary_tracking = True

        self.character_extractor = CharacterExtractor(chat_model=self.chat_model)
        self.character_portraits_generator = CharacterPortraitsGenerator(image_generator=self.image_generator)
        self.noteworthy_extractor = NoteworthyExtractor(chat_model=self.chat_model)
        self.noteworthy_image_generator = NoteworthyImageGenerator(image_generator=self.image_generator)
        self.environment_extractor = EnvironmentExtractor(chat_model=self.chat_model)
        self.environment_image_generator = EnvironmentImageGenerator(image_generator=self.image_generator)

        self.storyboard_artist = StoryboardArtist(
            chat_model=self.chat_model,
            enable_environment_bank=True,
        )
        self.reference_image_selector = ReferenceImageSelector(chat_model=self.chat_model)
        self.video_prompt_safety_rewriter = VideoPromptSafetyRewriter(chat_model=self.chat_model)

        self.agentic_memory_manager = AgenticMemoryManager(
            chat_model=self.chat_model,
            image_generator=self.image_generator,
            character_portraits_generator=self.character_portraits_generator,
            environment_image_generator=self.environment_image_generator,
            noteworthy_image_generator=self.noteworthy_image_generator,
            working_dir=working_dir,
            enable_noteworthy_boundary_controls=True,
            enable_structured_state_features=self.enable_structured_state_features,
            enable_full_dictionary_tracking=self.enable_full_dictionary_tracking,
            stage_action_chat_model=self.agentic_memory_chat_model,
            writer_chat_model=self.agentic_memory_writer_chat_model,
            verifier_chat_model=self.agentic_memory_verifier_chat_model,
            retriever_chat_model=self.agentic_memory_retriever_chat_model,
            interactive_benchmark_generation=self.interactive_benchmark_generation,
            save_training_data=self.save_agentic_memory_training_data,
        )


        self.working_dir = working_dir
        os.makedirs(self.working_dir, exist_ok=True)
        self._shot_resume_state = None

    @staticmethod
    def _normalize_interactive_edits(edits: List[Any]) -> List[Dict[str, Any]]:
        normalized: List[Dict[str, Any]] = []
        for item in edits or []:
            if hasattr(item, "model_dump"):
                raw = item.model_dump()
            elif hasattr(item, "__dataclass_fields__"):
                raw = {
                    "edit_id": getattr(item, "edit_id", ""),
                    "apply_before_shot_idx": getattr(item, "apply_before_shot_idx", None),
                    "raw_user_edit": getattr(item, "raw_user_edit", ""),
                }
            elif isinstance(item, dict):
                raw = dict(item)
            else:
                continue
            normalized.append({
                "edit_id": str(raw.get("edit_id") or "").strip(),
                "apply_before_shot_idx": int(raw.get("apply_before_shot_idx")),
                "raw_user_edit": str(raw.get("raw_user_edit") or "").strip(),
            })
        return sorted(
            normalized,
            key=lambda edit: (edit["apply_before_shot_idx"], edit["edit_id"]),
        )

    def _set_interactive_edits(self, edits: List[Dict[str, Any]]) -> None:
        grouped: Dict[int, List[Dict[str, Any]]] = {}
        for edit in edits or []:
            grouped.setdefault(int(edit["apply_before_shot_idx"]), []).append(dict(edit))
        self._interactive_edits_by_shot_idx = grouped
        if hasattr(self.agentic_memory_manager, "set_interactive_edits"):
            self.agentic_memory_manager.set_interactive_edits(edits)

    def _interactive_edits_for_shot(self, shot_idx: int) -> List[Dict[str, Any]]:
        if not self.interactive_benchmark_generation:
            return []
        return [dict(edit) for edit in self._interactive_edits_by_shot_idx.get(int(shot_idx), [])]

    def _active_interactive_edits_for_shot(
        self,
        shot_idx: int,
    ) -> List[Dict[str, Any]]:
        """Return every edit that is already effective for ``shot_idx``.

        Interactive edits use ``apply_before_shot_idx`` as an event boundary,
        but their user-facing semantics are persistent (for example, "from
        this shot onward"). Keeping this separate from
        ``_interactive_edits_for_shot`` preserves the distinction between a
        newly arrived edit event and the cumulative state constraints that
        later shots must continue to honor.
        """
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

    @staticmethod
    def _format_interactive_edit_block(
        label: str,
        edits: Optional[List[Dict[str, Any]]],
    ) -> str:
        if not edits:
            return ""
        return (
            f"[{label}]\n"
            f"{json.dumps(edits, ensure_ascii=False, indent=2)}\n\n"
            "[Interactive edit instructions]\n"
            "- These edit instructions apply to this shot's generated visual result.\n"
            "- When an edit conflicts with stale reference appearance, prior memory text, "
            "or older visual wording, the edit instruction MUST take priority for the "
            "edited attribute.\n"
            "- Preserve valid identity, layout, and continuity that the edit does not "
            "change. Do NOT modify earlier shots.\n"
        )

    def _frame_desc_with_interactive_edits(
        self,
        frame_desc: str,
        edits: Optional[List[Dict[str, Any]]],
    ) -> str:
        block = self._format_interactive_edit_block(
            "interactive_user_edits_for_current_shot",
            edits,
        )
        if not block:
            return frame_desc
        return f"{block}\n<FRAME_DESCRIPTION_AFTER_EDITS>\n{frame_desc}\n</FRAME_DESCRIPTION_AFTER_EDITS>"

    def _video_prompt_with_interactive_edits(
        self,
        motion_desc: str,
        edits: Optional[List[Dict[str, Any]]],
    ) -> str:
        # Image-to-video can animate old edit imperatives again (e.g. replay a
        # relocation). For boundary edits already rendered in the first frame,
        # allow the edited shot's motion description to be the sole action cue.
        # Frame generation, decomposition and memory still receive the edits.
        if not self.repeat_interactive_edits_in_video_prompt:
            return motion_desc
        block = self._format_interactive_edit_block(
            "interactive_user_edits_for_current_shot",
            edits,
        )
        if not block:
            return motion_desc
        return f"{block}\n{motion_desc}"

    def _initial_memory_cache_path(self, memory_dir: str, filename: str) -> str:
        path = os.path.join(self.working_dir, "agentic_memory", memory_dir, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def _load_initial_memory_cache(self, memory_dir: str, filename: str, legacy_filename: str) -> Tuple[Optional[object], str]:
        path = self._initial_memory_cache_path(memory_dir, filename)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f), path

        legacy_path = os.path.join(self.working_dir, legacy_filename)
        if os.path.exists(legacy_path):
            with open(legacy_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=4)
            return payload, legacy_path

        return None, path

    def _save_initial_memory_cache(self, memory_dir: str, filename: str, payload: object) -> str:
        path = self._initial_memory_cache_path(memory_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=4)
        return path

    async def _canonicalize_initial_noteworthy(
        self,
        noteworthy: List[NoteworthyInScene],
    ) -> Tuple[List[NoteworthyInScene], List[Dict]]:
        """Filter initialization noteworthy candidates before image generation.

        Initialization has no video evidence, so it uses a stricter standard
        than runtime verifier: ambiguous boundary cases are rejected instead of
        receiving object references.
        """
        kept: List[NoteworthyInScene] = []
        audit: List[Dict] = []

        async def _classify(item: NoteworthyInScene) -> Tuple[NoteworthyInScene, object]:
            text = " ".join([
                getattr(item, "identifier_in_scene", "") or "",
                getattr(item, "category", "") or "",
                getattr(item, "static_features", "") or "",
                getattr(item, "state_description", "") or "",
                getattr(item, "narrative_significance", "") or "",
                getattr(item, "planning_note", "") or "",
            ])
            decision = await classify_noteworthy_scope_llm(
                chat_model=self.chat_model,
                text=text,
                category=getattr(item, "category", None),
                associated_character=getattr(item, "associated_character", None),
                associated_environment=getattr(item, "associated_environment", None),
                state_features=getattr(item, "state_features", None) or {},
                initialization=True,
            )
            return item, decision

        results = await asyncio.gather(
            *[_classify(item) for item in (noteworthy or [])],
            return_exceptions=False,
        )
        for item, decision in results:
            keep = decision.decision == "keep_noteworthy"
            if keep:
                kept.append(item)
            audit.append({
                "identifier": getattr(item, "identifier_in_scene", ""),
                "category": getattr(item, "category", ""),
                "scope": decision.scope,
                "decision": "kept" if keep else "rejected",
                "reason": decision.reason,
                "classifier_source": getattr(decision, "source", ""),
                "confidence": getattr(decision, "confidence", None),
                "planned_future_only": bool(getattr(item, "planned_future_only", False)),
                "initial_state_is_available": bool(getattr(item, "initial_state_is_available", True)),
                "first_appearance_shot": getattr(item, "first_appearance_shot", None),
                "associated_character": getattr(item, "associated_character", None),
                "associated_environment": getattr(item, "associated_environment", None),
                "static_features": getattr(item, "static_features", ""),
                "state_description": getattr(item, "state_description", ""),
            })
        self._save_initial_memory_cache(
            "noteworthy_memory",
            "initial_scope_filter.json",
            {"items": audit},
        )
        rejected = sum(1 for row in audit if row.get("decision") == "rejected")
        if rejected:
            print(f"🧹 Filtered {rejected} initialization noteworthy candidates by scope.")
        return kept, audit

    @classmethod
    def init_from_config(
        cls,
        config_path: str | os.PathLike | dict,
        working_dir: Optional[str] = None,
        interactive_benchmark_generation: Optional[bool] = None,
    ):
        if isinstance(config_path, dict):
            config = config_path
        else:
            with open(config_path, encoding="utf-8") as stream:
                config = yaml.safe_load(stream)
        if not isinstance(config, dict):
            raise ValueError("The configuration must be a mapping")
        from production_quality.prompt_only_pipeline import PromptOnlyGenerationPipeline

        if interactive_benchmark_generation is None:
            input_config = config.get("input") or {}
            benchmark_config = input_config.get("t2v_memory_benchmark") or {}
            interactive_benchmark_generation = bool(benchmark_config.get("interactive_generation", False))

        repeat_interactive_edits_in_video_prompt = read_repeat_interactive_edits(config)
        chat_model_args = config["chat_model"]["init_args"]
        chat_model = init_chat_model(**chat_model_args)
        agentic_memory_config = role_fields(config.get("agentic_memory") or {})
        agentic_memory_chat_model = None
        agentic_memory_writer_chat_model = None
        agentic_memory_verifier_chat_model = None
        agentic_memory_retriever_chat_model = None
        if isinstance(agentic_memory_config, dict):
            use_global_chat_model = bool(
                agentic_memory_config.get("use_global_chat_model", False)
            )
            if not use_global_chat_model:
                agentic_memory_chat_config = agentic_memory_config.get("chat_model")
                if isinstance(agentic_memory_chat_config, dict):
                    agentic_memory_chat_args = agentic_memory_chat_config.get("init_args")
                    if agentic_memory_chat_args:
                        agentic_memory_chat_model = init_chat_model(
                            **agentic_memory_chat_args
                        )
            stage_models = {}
            for stage_name in ("writer", "verifier", "retriever"):
                stage_config = agentic_memory_config.get(
                    f"{stage_name}_chat_model"
                )
                if not isinstance(stage_config, dict):
                    continue
                stage_args = stage_config.get("init_args")
                if stage_args:
                    stage_models[stage_name] = init_chat_model(**stage_args)
            agentic_memory_writer_chat_model = stage_models.get("writer")
            agentic_memory_verifier_chat_model = stage_models.get("verifier")
            agentic_memory_retriever_chat_model = stage_models.get("retriever")

        # Create separate rate limiters for each service
        chat_model_rpm = config.get("chat_model", {}).get("max_requests_per_minute", None)
        chat_model_rpd = config.get("chat_model", {}).get("max_requests_per_day", None)
        image_generator_rpm = config.get("image_generator", {}).get("max_requests_per_minute", None)
        image_generator_rpd = config.get("image_generator", {}).get("max_requests_per_day", None)
        video_generator_rpm = config.get("video_generator", {}).get("max_requests_per_minute", None)
        video_generator_rpd = config.get("video_generator", {}).get("max_requests_per_day", None)

        chat_model_rate_limiter = RateLimiter(
            max_requests_per_minute=chat_model_rpm,
            max_requests_per_day=chat_model_rpd
        ) if (chat_model_rpm or chat_model_rpd) else None

        image_rate_limiter = RateLimiter(
            max_requests_per_minute=image_generator_rpm,
            max_requests_per_day=image_generator_rpd
        ) if (image_generator_rpm or image_generator_rpd) else None

        video_rate_limiter = RateLimiter(
            max_requests_per_minute=video_generator_rpm,
            max_requests_per_day=video_generator_rpd
        ) if (video_generator_rpm or video_generator_rpd) else None

        # Display rate limiting configuration
        if chat_model_rate_limiter:
            limits = []
            if chat_model_rpm:
                limits.append(f"{chat_model_rpm} req/min")
            if chat_model_rpd:
                limits.append(f"{chat_model_rpd} req/day")
            print(f"Chat model rate limiting: {', '.join(limits)}")

        if image_rate_limiter:
            limits = []
            if image_generator_rpm:
                limits.append(f"{image_generator_rpm} req/min")
            if image_generator_rpd:
                limits.append(f"{image_generator_rpd} req/day")
            print(f"Image generator rate limiting: {', '.join(limits)}")

        if video_rate_limiter:
            limits = []
            if video_generator_rpm:
                limits.append(f"{video_generator_rpm} req/min")
            if video_generator_rpd:
                limits.append(f"{video_generator_rpd} req/day")
            print(f"Video generator rate limiting: {', '.join(limits)}")

        image_generator_cls_module, image_generator_cls_name = config["image_generator"]["class_path"].rsplit(".", 1)
        image_generator_cls = getattr(importlib.import_module(image_generator_cls_module), image_generator_cls_name)
        image_generator_args = dict(config["image_generator"]["init_args"])
        image_generator_args["rate_limiter"] = image_rate_limiter
        image_generator = image_generator_cls(**image_generator_args)

        video_generator_cls_module, video_generator_cls_name = config["video_generator"]["class_path"].rsplit(".", 1)
        video_generator_cls = getattr(importlib.import_module(video_generator_cls_module), video_generator_cls_name)
        video_generator_args = dict(config["video_generator"]["init_args"])
        video_generator_args["rate_limiter"] = video_rate_limiter
        video_generator = video_generator_cls(**video_generator_args)

        return PromptOnlyGenerationPipeline(
            chat_model=chat_model,
            image_generator=image_generator,
            video_generator=video_generator,
            working_dir=working_dir or config["working_dir"],
            agentic_memory_config=agentic_memory_config,
            agentic_memory_chat_model=agentic_memory_chat_model,
            agentic_memory_writer_chat_model=agentic_memory_writer_chat_model,
            agentic_memory_verifier_chat_model=agentic_memory_verifier_chat_model,
            agentic_memory_retriever_chat_model=agentic_memory_retriever_chat_model,
            interactive_benchmark_generation=interactive_benchmark_generation,
            repeat_interactive_edits_in_video_prompt=repeat_interactive_edits_in_video_prompt,
            quality_config=config,
        )

    async def __call__(
        self,
        script: str,
        user_requirement: str,
        style: str,
        characters: List[CharacterInScene] = None,
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None,
        environments: List[EnvironmentInScene] = None,
        environment_images_registry: Optional[Dict[str, Dict[str, str]]] = None,
        noteworthy: Optional[List[NoteworthyInScene]] = None,
        noteworthy_images_registry: Optional[Dict[str, Dict[str, str]]] = None,
        preplanned_storyboard: Optional[List[ShotBriefDescription]] = None,
        scene_idx: int = 0,
        interactive_edits: Optional[List[Any]] = None,
        stop_after_initial_memory_bank: bool = False,
    ):
        if not preplanned_storyboard:
            raise ValueError("A benchmark case must supply a nonempty preplanned storyboard.")
        # --- Set up pipeline-level timing & debug file logger ---
        timer = PipelineTimer()
        timer.start_pipeline()
        self._pipeline_timer = timer
        debug_log_handler = setup_file_logger(self.working_dir)
        pipeline_logger = logging.getLogger("pipeline")
        pipeline_logger.info(
            "Pipeline started — working_dir=%s, frame_mode=i2v_first_frame",
            self.working_dir,
        )

        try:
            return await self._run_pipeline(
                timer=timer,
                script=script,
                user_requirement=user_requirement,
                style=style,
                characters=characters,
                character_portraits_registry=character_portraits_registry,
                environments=environments,
                environment_images_registry=environment_images_registry,
                noteworthy=noteworthy,
                noteworthy_images_registry=noteworthy_images_registry,
                preplanned_storyboard=preplanned_storyboard,
                scene_idx=scene_idx,
                interactive_edits=interactive_edits,
                stop_after_initial_memory_bank=stop_after_initial_memory_bank,
            )
        finally:
            # Always save the timing report, even on failure
            timer.save(self.working_dir)
            self._pipeline_timer = None
            pipeline_logger.info("Pipeline finished — timing report saved.")
            # Remove the debug handler to avoid accumulating handlers
            logging.getLogger().removeHandler(debug_log_handler)
            debug_log_handler.close()

    async def _run_pipeline(
        self,
        timer: "PipelineTimer",
        script: str,
        user_requirement: str,
        style: str,
        characters: List[CharacterInScene] = None,
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]] = None,
        environments: List[EnvironmentInScene] = None,
        environment_images_registry: Optional[Dict[str, Dict[str, str]]] = None,
        noteworthy: Optional[List[NoteworthyInScene]] = None,
        noteworthy_images_registry: Optional[Dict[str, Dict[str, str]]] = None,
        preplanned_storyboard: Optional[List[ShotBriefDescription]] = None,
        scene_idx: int = 0,
        interactive_edits: Optional[List[Any]] = None,
        stop_after_initial_memory_bank: bool = False,
    ):
        pipeline_logger = logging.getLogger("pipeline")
        active_interactive_edits = (
            self._normalize_interactive_edits(interactive_edits or [])
            if self.interactive_benchmark_generation
            else []
        )
        self._set_interactive_edits(active_interactive_edits)

        # ============================================================
        # Phase A: Text extraction (initial character/environment/noteworthy)
        # ============================================================
        if characters is None:
            async with timer.step("Extract characters"):
                characters = await self.extract_characters(script=script)
                pipeline_logger.info("Extracted %d characters.", len(characters))

        # Store style for later access by sub-methods
        self._current_style = style

        if environments is None:
            async with timer.step("Extract environments"):
                environments = await self.extract_environments(script=script)
                pipeline_logger.info("Extracted %d environments.", len(environments))

        if noteworthy is None:
            async with timer.step("Extract noteworthy"):
                noteworthy = await self.extract_noteworthy(script=script)
                pipeline_logger.info("Extracted %d noteworthy entities.", len(noteworthy))
        else:
            noteworthy = [item for item in noteworthy if not is_planned_future_noteworthy(item)]
        noteworthy, noteworthy_scope_audit = await self._canonicalize_initial_noteworthy(noteworthy)
        noteworthy_allowed_names = {item.identifier_in_scene for item in noteworthy}
        pipeline_logger.info(
            "Initial noteworthy scope filter kept %d entities; rejected %d.",
            len(noteworthy),
            sum(1 for row in noteworthy_scope_audit if row.get("decision") == "rejected"),
        )

        # ============================================================
        # Phase B: Creative planning — storyboard without preplanned states
        # ============================================================
        async with timer.step("Design storyboard"):
            storyboard = await self.design_storyboard(
                script=script,
                characters=characters,
                environments=environments,
                user_requirement=user_requirement,
                preplanned_storyboard=preplanned_storyboard,
            )
            pipeline_logger.info("Storyboard designed with %d shots.", len(storyboard))

        # ============================================================
        # Phase C: Spatial constraint aggregation + image generation
        # ============================================================
        spatial_constraints = None
        async with timer.step("Aggregate spatial constraints"):
            from agents.vlm_description_aligner import VLMDescriptionAligner
            aligner = VLMDescriptionAligner(chat_model=self.chat_model)
            spatial_constraints = await aligner.aggregate_spatial_constraints(
                storyboard=storyboard,
                environments=environments,
            )
            pipeline_logger.info(
                "Aggregated spatial constraints for %d environments.",
                len(spatial_constraints),
            )

        # Generate character portraits, environment images, and noteworthy images.
        async with timer.step("Generate initial reference images"):
            # --- Character portraits ---
            portrait_task = None
            if character_portraits_registry is None:
                character_portraits_registry, loaded_path = self._load_initial_memory_cache(
                    "character_memory",
                    "initial_portraits_registry.json",
                    "character_portraits_registry.json",
                )
                if character_portraits_registry is not None:
                    print(f"🚀 Loaded {len(character_portraits_registry)} character portraits from {loaded_path}.")
                else:
                    print(f"🔍 Generating initial character portraits...")
                    portrait_task = self.generate_character_portraits(
                        characters=characters,
                        character_portraits_registry=None,
                        style=style,
                    )

            # --- Environment images ---
            env_task = None
            if environment_images_registry is None:
                env_task = self.generate_environment_images(
                    environments=environments,
                    environment_images_registry=None,
                    style=style,
                    spatial_constraints=spatial_constraints,
                )

            note_task = None
            if noteworthy_images_registry is None:
                note_task = self.generate_noteworthy_images(
                    noteworthy=noteworthy,
                    noteworthy_images_registry=None,
                    style=style,
                )

            # Run both in parallel when both need generation
            pending = [task for task in (portrait_task, env_task, note_task) if task]
            if pending:
                results = await asyncio.gather(*pending)
                idx = 0
                if portrait_task:
                    character_portraits_registry = results[idx]
                    idx += 1
                if env_task:
                    environment_images_registry = results[idx]
                    idx += 1
                if note_task:
                    noteworthy_images_registry = results[idx]

            # Save portrait registry if newly generated
            if portrait_task:
                self._save_initial_memory_cache(
                    "character_memory",
                    "initial_portraits_registry.json",
                    character_portraits_registry,
                )
                print(f"☑️ Generated {len(character_portraits_registry)} character portraits.")

            pipeline_logger.info(
                "Character portraits: %d entries. Environment images: %d entries.",
                len(character_portraits_registry or {}),
                len(environment_images_registry or {}),
            )

        # Ensure registries are not None
        if character_portraits_registry is None:
            character_portraits_registry = {}
        if environment_images_registry is None:
            environment_images_registry = {}
        noteworthy_images_registry = {
            name: data for name, data in (noteworthy_images_registry or {}).items()
            if name in noteworthy_allowed_names
        }
        self._save_initial_memory_cache(
            "noteworthy_memory", "initial_images_registry.json", noteworthy_images_registry,
        )

        # ============================================================
        # Phase D: Initialize agentic memory + decompose
        # ============================================================
        # --- Agentic Memory: initialize memory stores ---
        async with timer.step("Initialize agentic memory"):
            print("🧠 Initializing Agentic Memory...")
            await self.agentic_memory_manager.initialize_from_pipeline(
                characters=characters,
                character_portraits_registry=character_portraits_registry,
                environments=environments,
                environment_images_registry=environment_images_registry,
                noteworthy=noteworthy,
                noteworthy_images_registry=noteworthy_images_registry,
                style=style,
                script=script,
            )
            print("☑️ Agentic Memory initialized.")
            pipeline_logger.info("Agentic Memory initialized.")

        if stop_after_initial_memory_bank:
            self._save_storyboard(storyboard)
            marker_path = self._save_initial_memory_cache(
                "planning",
                "initialization_complete.json",
                {
                    "status": "initial_memory_bank_complete",
                    "character_count": len(characters),
                    "environment_count": len(environments),
                    "noteworthy_count": len(noteworthy),
                    "shot_generation_started": False,
                },
            )
            print(
                "⏹️ Initial memory bank and GPT image references are complete; "
                "stopping before shot 0."
            )
            pipeline_logger.info(
                "Initialization-only run complete; marker=%s", marker_path
            )
            return None

        resume_start_idx = (
            self._shot_resume_state.next_shot_idx
            if self._shot_resume_state is not None
            else 0
        )
        if resume_start_idx:
            print(
                f"⏩ Shot-level resume: preserving completed shots 0-"
                f"{resume_start_idx - 1}; continuing at shot {resume_start_idx}."
            )
            pipeline_logger.info(
                "Shot-level resume selected a completed prefix of %d shot(s).",
                resume_start_idx,
            )
        else:
            async with timer.step("Plan first shot memory references"):
                first_plan = await self.agentic_memory_manager.plan_initial_shot_references(storyboard)
                self._save_storyboard(storyboard)
                applied_count = len((first_plan or {}).get("applied_updates") or [])
                pipeline_logger.info(
                    "Initial shot memory reference planning complete: %d update(s).",
                    applied_count,
                )

        shot_descriptions: List[Optional[ShotDescription]] = [None] * len(storyboard)
        for completed_idx in range(resume_start_idx):
            cached_description_path = os.path.join(
                self.working_dir,
                "shots",
                str(completed_idx),
                "shot_description.json",
            )
            with open(cached_description_path, "r", encoding="utf-8") as f:
                shot_descriptions[completed_idx] = ShotDescription.model_validate(
                    json.load(f)
                )


        async with timer.step("Generate clips with delayed decomposition", detail=f"{len(storyboard)} shots"):
            for shot_brief_description in storyboard:
                shot_idx = shot_brief_description.idx
                if shot_idx < resume_start_idx:
                    pipeline_logger.info(
                        "Shot %d restored from the validated resume prefix.",
                        shot_idx,
                    )
                    continue
                pipeline_logger.info(
                    "Starting shot %d: decompose after memory planning, then generate clip.",
                    shot_idx,
                )
                if shot_idx > 0:
                    self.agentic_memory_manager.restore_completed_registry_snapshot(shot_idx - 1)
                shot_description = await self.decompose_visual_description_for_single_shot_brief_description(
                    shot_brief_description=shot_brief_description,
                    prev_visual_desc=(
                        (
                            shot_descriptions[shot_idx - 1].visual_desc
                            if shot_descriptions[shot_idx - 1] is not None
                            else storyboard[shot_idx - 1].visual_desc
                        )
                        if shot_idx > 0
                        else None
                    ),
                    next_visual_desc=(
                        None
                        if self.interactive_benchmark_generation
                        else (
                            storyboard[shot_idx + 1].visual_desc
                            if shot_idx + 1 < len(storyboard)
                            else None
                        )
                    ),
                    interactive_user_edits=self._active_interactive_edits_for_shot(
                        shot_idx
                    ),
                )
                shot_descriptions[shot_idx] = shot_description
                self._save_storyboard(storyboard)

                causal_next_shot_visual_desc = (
                    await self._build_causal_next_shot_visual_preview(
                        current_shot_description=shot_description,
                        storyboard=storyboard,
                    )
                )
                causal_context_shot_descriptions = [
                    shot.model_copy(deep=True) for shot in storyboard
                ]
                causal_context_shot_descriptions[shot_idx].visual_desc = (
                    shot_description.visual_desc
                )
                if (
                    causal_next_shot_visual_desc is not None
                    and shot_idx + 1 < len(causal_context_shot_descriptions)
                ):
                    causal_context_shot_descriptions[
                        shot_idx + 1
                    ].visual_desc = causal_next_shot_visual_desc

                await self.generate_frames_for_single_shot(
                    shot_idx=shot_description.idx,
                    shot_descriptions=shot_descriptions,
                )
                await self.generate_video_and_update_agentic_memory(
                    shot_description=shot_description,
                    shot_descriptions=storyboard,
                    characters=characters,
                    environments=environments,
                    style=style,
                    causal_context_shot_descriptions=(
                        causal_context_shot_descriptions
                    ),
                    causal_next_shot_visual_desc=(
                        causal_next_shot_visual_desc
                    ),
                )
                resume_state = write_resume_checkpoint(
                    self.working_dir,
                    storyboard,
                    shot_idx,
                    video_validator=validate_video_file,
                )
                if resume_state is None:
                    logging.warning(
                        "Shot %d completed but did not satisfy the durable resume "
                        "checkpoint requirements.",
                        shot_idx,
                    )
                else:
                    self._shot_resume_state = resume_state
            pipeline_logger.info("All delayed decomposition, frame, video, and memory steps completed.")

        completed_shot_descriptions: List[ShotDescription] = [
            sd for sd in shot_descriptions if sd is not None
        ]
        if len(completed_shot_descriptions) != len(storyboard):
            raise RuntimeError(
                "Delayed decomposition did not produce a ShotDescription for every storyboard shot."
            )
        shot_descriptions = completed_shot_descriptions

        shot_video_paths = {
            shot.idx: os.path.join(self.working_dir, "shots", str(shot.idx), "video.mp4")
            for shot in shot_descriptions
        }

        async with timer.step("Concatenate videos"):
            final_video_path = os.path.join(self.working_dir, "final_video.mp4")
            if os.path.exists(final_video_path):
                try:
                    validate_video_file(final_video_path)
                    print(f"🚀 Skipped concatenating videos, already exists.")
                except VideoValidationError as exc:
                    print(f"⚠️ Existing final video is invalid, regenerating: {exc}")
                    os.remove(final_video_path)

            if not os.path.exists(final_video_path):
                print(f"🎬 Starting concatenating videos...")
                concatenate_videos_with_ffmpeg(
                    [shot_video_paths[shot_description.idx] for shot_description in shot_descriptions],
                    final_video_path,
                    preset="medium",
                )
                print(f"☑️ Concatenated videos, saved to {final_video_path}.")
            pipeline_logger.info("Video concatenation done — %s", final_video_path)

        # --- Generate video with reference image panel ---
        async with timer.step("Generate reference panel video"):
            final_video_with_refs_path = os.path.join(self.working_dir, "final_video_with_refs.mp4")
            if os.path.exists(final_video_with_refs_path):
                try:
                    validate_video_file(final_video_with_refs_path)
                    print(f"🚀 Skipped generating video with reference panel, already exists.")
                except VideoValidationError as exc:
                    print(f"⚠️ Existing reference panel video is invalid, regenerating: {exc}")
                    os.remove(final_video_with_refs_path)

            if not os.path.exists(final_video_with_refs_path):
                print(f"🎬 Generating video with reference image panel...")
                from utils.video import create_video_with_reference_panel
                shot_indices = [sd.idx for sd in shot_descriptions]
                create_video_with_reference_panel(
                    final_video_path=final_video_path,
                    shot_video_paths=shot_video_paths,
                    shot_indices=shot_indices,
                    working_dir=self.working_dir,
                    output_path=final_video_with_refs_path,
                )
                print(f"☑️ Generated video with reference panel, saved to {final_video_with_refs_path}.")

        pipeline_logger.info("Pipeline complete — final_video=%s", final_video_path)
        return final_video_path

    @staticmethod
    def _shot_description_dump_for_active_profile(shot_description: ShotDescription) -> Dict:
        data = shot_description.model_dump()
        source_clip_indices = list(data.get("source_clip_indices") or [])
        duration_sec = int(data.get("duration_sec") or 5)
        if not source_clip_indices and duration_sec <= 5:
            for field in (
                "duration_sec",
                "source_clip_indices",
                "source_time_segments",
                "long_shot_reason",
            ):
                data.pop(field, None)
        return data

    def _record_substep_duration(
        self,
        group: str,
        step_name: str,
        start_time: float,
        *,
        shot_idx: Optional[int] = None,
        detail: str = "",
        status: str = "success",
    ) -> None:
        timer = getattr(self, "_pipeline_timer", None)
        if timer is None:
            return
        timer.record_substep(
            group=group,
            step_name=step_name,
            duration_seconds=time.time() - start_time,
            detail=detail,
            status=status,
            shot_idx=shot_idx,
        )

    @staticmethod
    def _agentic_memory_status_message(shot_idx: int, observation_log: str) -> Optional[str]:
        observation_log = observation_log or ""
        if "memory_complete.json exists" in observation_log:
            return (
                f"⏭️ Agentic memory: shot {shot_idx} already processed; "
                "replayed cached storyboard sync."
            )
        if "compact memory gate skipped sampling through verification" in observation_log:
            return (
                f"⏭️ Agentic memory: shot {shot_idx} compact gate skipped "
                f"sampling through verification; {observation_log}"
            )
        return None

    async def generate_frames_for_single_shot(
        self,
        shot_idx: int,
        shot_descriptions: List[ShotDescription],
    ):
        sd_cur = shot_descriptions[shot_idx]
        current_first_frame_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", "first_frame.png")
        if os.path.exists(current_first_frame_path):
            print(f"🚀 Skipped frame preparation for shot {shot_idx}, frames already exist.")
            timer = getattr(self, "_pipeline_timer", None)
            if timer is not None:
                timer.record_substep(
                    group="clip_generation",
                    step_name="first_frame",
                    duration_seconds=0.0,
                    detail="skipped existing first_frame.png",
                    status="skipped",
                    shot_idx=shot_idx,
                )
            self.frame_events[shot_idx]["first_frame"].set()
            return

        # Wait for earlier shots to finish agentic-memory processing before
        # querying references for this shot.
        earlier_shot_idxs = [sid for sid in self.agentic_memory_events if sid < shot_idx]
        if earlier_shot_idxs:
            await asyncio.gather(*(
                self.agentic_memory_events[sid].wait() for sid in earlier_shot_idxs
            ))

        sd = shot_descriptions[shot_idx]

        await self.generate_frame_for_single_shot(
            shot_idx=shot_idx,
            frame_type="first_frame",
            frame_desc=sd.first_frame_desc,
            shot_description=sd,
        )

    async def _prepare_video_prompt(
        self,
        *,
        shot_description: ShotDescription,
        prompt: str,
        reference_image_paths: List[str],
    ) -> str:
        """Generation hook; baseline and full-quality behavior remain unchanged."""
        return prompt

    async def generate_video_for_single_shot(
        self,
        shot_description: ShotDescription,
        style: str,
    ):
        video_path = os.path.join(self.working_dir, "shots", f"{shot_description.idx}", "video.mp4")
        if os.path.exists(video_path):
            print(f"🚀 Skipped generating video for shot {shot_description.idx}, already exists.")
            timer = getattr(self, "_pipeline_timer", None)
            if timer is not None:
                timer.record_substep(
                    group="clip_generation",
                    step_name="video",
                    duration_seconds=0.0,
                    detail="skipped existing video.mp4",
                    status="skipped",
                    shot_idx=shot_description.idx,
                )
        else:
            await self.frame_events[shot_description.idx]["first_frame"].wait()
            video_start = time.time()
            frame_paths = [
                os.path.join(self.working_dir, "shots", f"{shot_description.idx}", "first_frame.png")
            ]
            interactive_user_edits = self._active_interactive_edits_for_shot(
                shot_description.idx
            )
            motion_desc = self._video_prompt_with_interactive_edits(
                shot_description.motion_desc,
                interactive_user_edits,
            )

            video_prompt = build_video_prompt(
                motion_desc=motion_desc,
                style=style,
                audio_desc=shot_description.audio_desc or "",
            )

            video_prompt = await self._prepare_video_prompt(
                shot_description=shot_description,
                prompt=video_prompt,
                reference_image_paths=frame_paths,
            )

            shot_dir = os.path.join(self.working_dir, "shots", f"{shot_description.idx}")
            with open(os.path.join(shot_dir, "video_prompt.txt"), "w", encoding="utf-8") as f:
                f.write(video_prompt)

            print(f"🎬 Starting video generation for shot {shot_description.idx}...")
            video_kwargs = {}
            video_kwargs["duration"] = getattr(shot_description, "duration_sec", 5)
            if getattr(self.video_generator, "supports_risk_control_prompt_rewrite", False):
                async def _rewrite_risk_control_prompt(
                    original_prompt: str,
                    provider_feedback: str = "",
                ) -> str:
                    rewritten_prompt = (
                        await self.video_prompt_safety_rewriter.rewrite_for_provider_retry(
                            original_prompt,
                            provider_feedback,
                        )
                    )
                    if rewritten_prompt and rewritten_prompt != original_prompt:
                        with open(
                            os.path.join(shot_dir, "video_prompt_retry_safe.txt"),
                            "w",
                            encoding="utf-8",
                        ) as f:
                            f.write(rewritten_prompt)
                        with open(
                            os.path.join(shot_dir, "video_prompt_retry_safe_meta.json"),
                            "w",
                            encoding="utf-8",
                        ) as f:
                            json.dump(
                                {
                                    "shot_idx": shot_description.idx,
                                    "provider_feedback": provider_feedback,
                                },
                                f,
                                ensure_ascii=False,
                                indent=2,
                            )
                    return rewritten_prompt

                video_kwargs["risk_control_prompt_rewriter"] = _rewrite_risk_control_prompt
            video_output = await self.video_generator.generate_single_video(
                prompt=video_prompt,
                reference_image_paths=frame_paths,
                resolution=getattr(self.video_generator, "resolution", "720p"),
                **video_kwargs,
            )
            if video_output.fmt == "url":
                print(f"🔗 Shot {shot_description.idx} video URL: {video_output.data}")
            video_output.save(video_path)
            if getattr(self.video_generator, "preserve_raw_video", False):
                shutil.copy2(video_path, os.path.join(shot_dir, "video_raw.mp4"))
            timing = await asyncio.to_thread(
                normalize_shot_duration, video_path, shot_description.duration_sec,
            )
            with open(os.path.join(shot_dir, "video_timing.json"), "w", encoding="utf-8") as f:
                json.dump(timing, f, indent=2)


            print(f"☑️ Generated video for shot {shot_description.idx}, saved to {video_path}.")
            self._record_substep_duration(
                "clip_generation",
                "video",
                video_start,
                shot_idx=shot_description.idx,
            )

    async def generate_video_and_update_agentic_memory(
        self,
        shot_description: ShotDescription,
        shot_descriptions: List[ShotDescription],
        characters: List[CharacterInScene],
        environments: List[EnvironmentInScene],
        style: str,
        causal_context_shot_descriptions: Optional[
            List[ShotBriefDescription]
        ] = None,
        causal_next_shot_visual_desc: Optional[str] = None,
    ):
        """Generate video for a shot, then run agentic memory analysis (Section 4.1)."""
        # First generate the video (reuse existing method)
        await self.generate_video_for_single_shot(
            shot_description=shot_description,
            style=style,
        )

        # Then process through agentic memory
        video_path = os.path.join(
            self.working_dir, "shots", f"{shot_description.idx}", "video.mp4"
        )
        if os.path.exists(video_path):
            memory_start = None
            try:
                print(f"🧠 Processing shot {shot_description.idx} for agentic memory...")
                memory_start = time.time()
                response = await self.agentic_memory_manager.process_shot(
                    video_path=video_path,
                    shot_description=shot_description,
                    shot_descriptions=shot_descriptions,
                    style=style,
                    characters=characters,
                    environments=environments,
                    causal_context_shot_descriptions=(
                        causal_context_shot_descriptions
                    ),
                    causal_next_shot_visual_desc=(
                        causal_next_shot_visual_desc
                    ),
                )
                self._record_substep_duration(
                    "agentic_memory",
                    "total",
                    memory_start,
                    shot_idx=shot_description.idx,
                )
                for stage_name, seconds in (response.timings or {}).items():
                    if stage_name == "total":
                        continue
                    timer = getattr(self, "_pipeline_timer", None)
                    if timer is not None:
                        timer.record_substep(
                            group="agentic_memory",
                            step_name=stage_name,
                            duration_seconds=seconds,
                            shot_idx=shot_description.idx,
                        )

                action_count = sum(
                    1 for a in response.actions if a.action_type != "NONE"
                )
                status_message = self._agentic_memory_status_message(
                    shot_description.idx,
                    response.observation_log or "",
                )
                if status_message:
                    print(status_message)
                elif action_count:
                    print(
                        f"✅ Agentic memory: {action_count} action(s) executed "
                        f"for shot {shot_description.idx}."
                    )
                    # Persist storyboard with updated character/env state maps
                    self._save_storyboard(shot_descriptions)
                else:
                    print(
                        f"ℹ️ Agentic memory: no changes for "
                        f"shot {shot_description.idx}."
                    )
            except Exception as e:
                if memory_start is not None:
                    self._record_substep_duration(
                        "agentic_memory",
                        "total",
                        memory_start,
                        shot_idx=shot_description.idx,
                        status="failed",
                    )
                logging.warning(
                    f"Agentic memory processing failed for shot "
                    f"{shot_description.idx}: {e}"
                )
            finally:
                self.agentic_memory_events[shot_description.idx].set()
        else:
            self.agentic_memory_events[shot_description.idx].set()

    def _build_agentic_reference_groups(
        self,
        *,
        query_result,
        frame_desc: str,
        shot_description: ShotDescription,
        frame_type: str,
    ) -> Dict[str, List[Tuple[str, str]]]:
        return {
            "environment": list(query_result.environment_refs or []),
            "character": list(query_result.character_refs or []),
            "noteworthy": list(query_result.noteworthy_refs or []),
        }

    async def generate_frame_for_single_shot(
        self,
        shot_idx: int,
        frame_type: Literal["first_frame"],
        frame_desc: str = "",
        shot_description: ShotDescription = None,
    ) -> ImageOutput:

        frame_image_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}.png")

        if os.path.exists(frame_image_path):
            print(f"🚀 Skipped generating {frame_type} for shot {shot_idx}, already exists.")
            timer = getattr(self, "_pipeline_timer", None)
            if timer is not None:
                timer.record_substep(
                    group="clip_generation",
                    step_name="first_frame",
                    duration_seconds=0.0,
                    detail="skipped existing first_frame.png",
                    status="skipped",
                    shot_idx=shot_idx,
                )

        else:
            print(f"🖼️ Starting {frame_type} generation for shot {shot_idx}...")
            frame_start = time.time()
            budgeted_reference_groups: Optional[Dict[str, List[Tuple[str, str]]]] = None
            agentic_style_text = ""

            if shot_description is None:
                raise ValueError("shot_description is required for agentic-memory frame generation")

            # --- Agentic Memory: query visual refs plus text-only style memory ---
            query_result = self.agentic_memory_manager.query_memories_for_frame(
                shot_description=shot_description,
            )
            agentic_style_text = query_result.style_text or ""
            budgeted_reference_groups = self._build_agentic_reference_groups(
                query_result=query_result,
                frame_desc=frame_desc,
                shot_description=shot_description,
                frame_type=frame_type,
            )
            if (
                query_result.character_refs
                or query_result.environment_refs
                or query_result.noteworthy_refs
            ):
                print(
                    f"📎 Agentic memory: {len(query_result.character_refs)} char refs, "
                    f"{len(query_result.environment_refs)} env refs, "
                    f"{len((budgeted_reference_groups or {}).get('noteworthy', query_result.noteworthy_refs))} noteworthy refs, "
                    f"style text={'yes' if query_result.style_text else 'no'} "
                    f"for {frame_type} of shot {shot_idx}."
                )

            selector_output_path = os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}_selector_output.json")
            if os.path.exists(selector_output_path):
                with open(selector_output_path, 'r', encoding='utf-8') as f:
                    selector_output = json.load(f)
                print(f"🚀 Loaded existing reference image selection and prompt for {frame_type} frame of shot {shot_idx} from {selector_output_path}.")
            else:
                print(f"🔍 Selecting reference images and generating prompt for {frame_type} frame of shot {shot_idx}...")
                shot_dir = os.path.join(self.working_dir, "shots", f"{shot_idx}")
                interactive_user_edits = self._active_interactive_edits_for_shot(
                    shot_idx
                )
                frame_desc_for_selection = self._frame_desc_with_interactive_edits(
                    frame_desc,
                    interactive_user_edits,
                )
                selector_output = await self.reference_image_selector.select_budgeted_reference_images_and_generate_prompt(
                    reference_groups=budgeted_reference_groups,
                    frame_description=frame_desc_for_selection,
                    mosaic_output_dir=shot_dir,
                    mosaic_filename_prefix=f"{frame_type}_mosaic",
                    pool_log_path=os.path.join(shot_dir, f"{frame_type}_candidate_pool.json"),
                )
                with open(selector_output_path, 'w', encoding='utf-8') as f:
                    json.dump(selector_output, f, ensure_ascii=False, indent=4)
                print(f"☑️ Selected reference images and generated prompt for {frame_type} frame of shot {shot_idx}, saved to {selector_output_path}.")

            reference_image_path_and_text_pairs, prompt = selector_output["reference_image_path_and_text_pairs"], selector_output["text_prompt"]
            prefix_prompt = ""
            for i, (image_path, text) in enumerate(reference_image_path_and_text_pairs):
                prefix_prompt += f"Image {i}: {text}\n"
            style_guidance = ""
            if agentic_style_text:
                style_guidance = (
                    "\n[Style Memory Text]\n"
                    f"Use this text-only visual style guidance: {agentic_style_text}\n"
                )
            interactive_user_edits = self._active_interactive_edits_for_shot(
                shot_idx
            )
            edit_guidance = ""
            if interactive_user_edits:
                edit_guidance = (
                    "\n"
                    + self._format_interactive_edit_block(
                        "interactive_user_edits_for_current_shot",
                        interactive_user_edits,
                    )
                )
            # Output-shape anchor: each reference is a mosaic panel containing
            # multiple sub-images for appearance lookup, but the image to
            # generate must be a SINGLE unified photographic frame, not a grid
            # / collage / split-panel output.
            output_anchor = (
                "\nTask: produce ONE single unified photographic frame (a single "
                "continuous image). The reference images may themselves be mosaic "
                "panels that bundle multiple sub-images for appearance lookup; "
                "those are guidance only and MUST NOT be reproduced as layout. "
                "Do not output a collage, grid, split panel, diptych, or "
                "side-by-side comparison.\n"
            )
            prompt = f"{prefix_prompt}{style_guidance}{output_anchor}{edit_guidance}\n{prompt}"
            reference_image_paths = [item[0] for item in reference_image_path_and_text_pairs]
            with open(
                os.path.join(self.working_dir, "shots", f"{shot_idx}", f"{frame_type}_prompt.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(prompt)

            frame_image: ImageOutput = await self.image_generator.generate_single_image(
                prompt=prompt,
                reference_image_paths=reference_image_paths,
                image_size="1K",
            )
            frame_image.save(frame_image_path)
            print(f"☑️ Generated {frame_type} frame for shot {shot_idx}, saved to {frame_image_path}.")
            self._record_substep_duration(
                "clip_generation",
                "first_frame",
                frame_start,
                shot_idx=shot_idx,
            )


        self.frame_events[shot_idx][frame_type].set()
        return frame_image_path


    async def _match_voice_from_bank(
        self,
        character_name: str,
        character_description: str,
        voice_bank: List[Dict],
    ) -> Optional[str]:
        """Use the chat model to find a matching voice in the global bank.

        Returns the ``voice_id`` if a suitable match is found, else ``None``.
        """
        if not voice_bank:
            return None

        bank_summary = "\n".join(
            f"  [{i}] voice_id={v['voice_id']}, "
            f"character_name={v.get('character_name', 'N/A')}, "
            f"description={v.get('description', 'N/A')}"
            for i, v in enumerate(voice_bank)
        )

        prompt = (
            f"I have a character named \"{character_name}\" with the following description:\n"
            f"  {character_description}\n\n"
            f"Here are the available voices in the voice bank:\n"
            f"{bank_summary}\n\n"
            f"Is there a voice in the bank that is a good match for this "
            f"character? A good match means the voice description/character "
            f"closely matches the gender, age, tone, and accent of the "
            f"target character.\n\n"
            f"Reply with ONLY the index number (e.g. 0, 1, 2, ...) of the "
            f"best matching voice, or \"NONE\" if no voice is a good match."
        )

        try:
            response = await self.chat_model.ainvoke(prompt)
            answer = response.content.strip()
            if answer.upper() == "NONE":
                return None
            # Extract first integer from the response
            import re
            match = re.search(r"\d+", answer)
            if match:
                idx = int(match.group())
                if 0 <= idx < len(voice_bank):
                    return voice_bank[idx]["voice_id"]
        except Exception as e:
            logging.warning("Voice matching failed: %s", e)

        return None


    async def extract_characters(
        self,
        script: str,
    ):
        raw, load_path = self._load_initial_memory_cache(
            "character_memory",
            "initial_entities.json",
            "characters.json",
        )

        if raw is not None:
            characters = [CharacterInScene.model_validate(character) for character in raw]
            print(f"🚀 Loaded {len(characters)} characters from {load_path}.")
        else:
            characters = await self.character_extractor.extract_characters(
                script,
                enable_structured_state_features=self.enable_structured_state_features,
                enable_full_dictionary_tracking=self.enable_full_dictionary_tracking,
                interactive_benchmark_generation=self.interactive_benchmark_generation,
            )
            save_path = self._save_initial_memory_cache(
                "character_memory",
                "initial_entities.json",
                [character.model_dump() for character in characters],
            )
            print(f"✅ Extracted {len(characters)} characters from script and saved to {save_path}.")

        if not self.enable_structured_state_features:
            for character in characters:
                character.state_features = {}

        for character in characters:
            self.character_portrait_events[character.idx] = asyncio.Event()

        return characters


    async def generate_character_portraits(
        self,
        characters: List[CharacterInScene],
        character_portraits_registry: Optional[Dict[str, Dict[str, Dict[str, str]]]],
        style: str,
    ):
        character_portraits_registry_path = self._initial_memory_cache_path(
            "character_memory",
            "initial_portraits_registry.json",
        )
        if character_portraits_registry is None:
            character_portraits_registry, _ = self._load_initial_memory_cache(
                "character_memory",
                "initial_portraits_registry.json",
                "character_portraits_registry.json",
            )
            character_portraits_registry = character_portraits_registry or {}


        tasks = [
            self.generate_portraits_for_single_character(character, style)
            for character in characters
            if character.identifier_in_scene not in character_portraits_registry
        ]
        if tasks:
            for future in asyncio.as_completed(tasks):
                character_portraits_registry.update(await future)
                with open(character_portraits_registry_path, 'w', encoding='utf-8') as f:
                    json.dump(character_portraits_registry, f, ensure_ascii=False, indent=4)

            print(f"✅ Completed character portrait generation for {len(characters)} characters.")
        else:
            print("🚀 All characters already have portraits, skipping portrait generation.")
        return character_portraits_registry


    async def generate_portraits_for_single_character(
        self,
        character: CharacterInScene,
        style: str,
    ):
        # Replace / with _ to avoid creating subdirectories
        safe_identifier = character.identifier_in_scene.replace("/", "_")
        version_dir = os.path.join(
            self.working_dir, "agentic_memory", "character_memory",
            "portraits", safe_identifier, "state_0", "version_0",
        )
        os.makedirs(version_dir, exist_ok=True)

        front_portrait_path = os.path.join(version_dir, "front.png")
        if os.path.exists(front_portrait_path):
            pass
        else:
            front_portrait_output = await self.character_portraits_generator.generate_front_portrait(character, style)
            front_portrait_output.save(front_portrait_path)


        side_portrait_path = os.path.join(version_dir, "side.png")
        if os.path.exists(side_portrait_path):
            pass
        else:
            side_portrait_output = await self.character_portraits_generator.generate_side_portrait(character, front_portrait_path)
            side_portrait_output.save(side_portrait_path)

        back_portrait_path = os.path.join(version_dir, "back.png")
        if os.path.exists(back_portrait_path):
            pass
        else:
            back_portrait_output = await self.character_portraits_generator.generate_back_portrait(character, front_portrait_path)
            back_portrait_output.save(back_portrait_path)

        self.character_portrait_events[character.idx].set()

        print(f"☑️ Completed character portrait generation for {character.identifier_in_scene}.")

        return {
            character.identifier_in_scene: {
                "front": {
                    "path": front_portrait_path,
                    "description": f"A front view portrait of {character.identifier_in_scene} in their initial appearance (original outfit).",
                },
                "side": {
                    "path": side_portrait_path,
                    "description": f"A side view portrait of {character.identifier_in_scene} in their initial appearance (original outfit).",
                },
                "back": {
                    "path": back_portrait_path,
                    "description": f"A back view portrait of {character.identifier_in_scene} in their initial appearance (original outfit).",
                },
            }
        }


    async def extract_environments(
        self,
        script: str,
    ):
        raw, load_path = self._load_initial_memory_cache(
            "environment_memory",
            "initial_entities.json",
            "environments.json",
        )

        if raw is not None:
            environments = [EnvironmentInScene.model_validate(env) for env in raw]
            print(f"🚀 Loaded {len(environments)} environments from {load_path}.")
        else:
            environments = await self.environment_extractor.extract_environments(
                script,
                enable_structured_state_features=False,
                interactive_benchmark_generation=self.interactive_benchmark_generation,
            )
            save_path = self._save_initial_memory_cache(
                "environment_memory",
                "initial_entities.json",
                [env.model_dump() for env in environments],
            )
            print(f"✅ Extracted {len(environments)} environments from script and saved to {save_path}.")

        for environment in environments:
            environment.state_features = {}

        for environment in environments:
            self.environment_image_events[environment.idx] = asyncio.Event()

        return environments

    async def extract_noteworthy(
        self,
        script: str,
    ):
        raw, load_path = self._load_initial_memory_cache(
            "noteworthy_memory",
            "initial_entities.json",
            "noteworthy.json",
        )

        if raw is not None:
            if isinstance(raw, dict):
                raw_items = raw.get("entities") or raw.get("noteworthy") or []
                # Older caches may identify deferred items in a separate name list.
                future_names = set(raw.get("planned_future_entities") or [])
                raw_items = [item for item in raw_items if item.get("identifier_in_scene") not in future_names]
            else:
                raw_items = raw
            noteworthy = [NoteworthyInScene.model_validate(item) for item in raw_items]
        else:
            noteworthy = await self.noteworthy_extractor.extract_noteworthy(
                script,
                interactive_benchmark_generation=self.interactive_benchmark_generation,
            )

        noteworthy = [item for item in noteworthy if not is_planned_future_noteworthy(item)]
        if raw is None:
            save_path = self._save_initial_memory_cache(
                "noteworthy_memory",
                "initial_entities.json",
                {"entities": [item.model_dump() for item in noteworthy]},
            )
            print(f"✅ Extracted {len(noteworthy)} noteworthy entities from script and saved to {save_path}.")
        else:
            print(f"🚀 Loaded {len(noteworthy)} noteworthy entities from {load_path}.")

        for item in noteworthy:
            item.state_features = {}

        return noteworthy

    async def generate_noteworthy_images(
        self,
        noteworthy: List[NoteworthyInScene],
        noteworthy_images_registry: Optional[Dict[str, Dict[str, str]]],
        style: str,
    ):
        registry_path = self._initial_memory_cache_path(
            "noteworthy_memory",
            "initial_images_registry.json",
        )
        if noteworthy_images_registry is None:
            noteworthy_images_registry, _ = self._load_initial_memory_cache(
                "noteworthy_memory",
                "initial_images_registry.json",
                "noteworthy_images_registry.json",
            )
            noteworthy_images_registry = noteworthy_images_registry or {}

        image_items = [item for item in noteworthy if not is_planned_future_noteworthy(item)]
        tasks = [
            self.generate_image_for_single_noteworthy(item, style)
            for item in image_items
            if item.identifier_in_scene not in noteworthy_images_registry
        ]
        if tasks:
            for future in asyncio.as_completed(tasks):
                noteworthy_images_registry.update(await future)
                with open(registry_path, "w", encoding="utf-8") as f:
                    json.dump(noteworthy_images_registry, f, ensure_ascii=False, indent=4)
            print(f"✅ Completed noteworthy image generation for {len(image_items)} entities.")
        else:
            print("🚀 All noteworthy entities already have images, skipping image generation.")
        return noteworthy_images_registry

    async def generate_image_for_single_noteworthy(
        self,
        item: NoteworthyInScene,
        style: str,
    ):
        safe_identifier = item.identifier_in_scene.replace("/", "_")
        safe_id = safe_identifier.replace(" ", "_")
        version_dir = os.path.join(
            self.working_dir, "agentic_memory", "noteworthy_memory",
            safe_id, "state_0", "version_0",
        )
        os.makedirs(version_dir, exist_ok=True)
        image_path = os.path.join(version_dir, "noteworthy.png")
        if not os.path.exists(image_path):
            output = await self.noteworthy_image_generator.generate_noteworthy_image(item, style)
            output.save(image_path)
        print(f"☑️ Completed noteworthy image generation for {item.identifier_in_scene}.")
        return {
            item.identifier_in_scene: {
                "path": image_path,
                "description": (
                    f"A clean white-background reference image of noteworthy object "
                    f"{item.identifier_in_scene}. {item.static_features} {item.state_description}"
                ),
            }
        }

    async def generate_environment_images(
        self,
        environments: List[EnvironmentInScene],
        environment_images_registry: Optional[Dict[str, Dict[str, str]]],
        style: str,
        spatial_constraints: Optional[Dict[str, str]] = None,
    ):
        environment_images_registry_path = self._initial_memory_cache_path(
            "environment_memory",
            "initial_images_registry.json",
        )
        if environment_images_registry is None:
            environment_images_registry, _ = self._load_initial_memory_cache(
                "environment_memory",
                "initial_images_registry.json",
                "environment_images_registry.json",
            )
            environment_images_registry = environment_images_registry or {}

        tasks = [
            self.generate_images_for_single_environment(
                environment, style,
                spatial_constraints=(
                    spatial_constraints.get(environment.identifier_in_scene)
                    if spatial_constraints else None
                ),
            )
            for environment in environments
            if environment.identifier_in_scene not in environment_images_registry
        ]
        if tasks:
            for future in asyncio.as_completed(tasks):
                environment_images_registry.update(await future)
                with open(environment_images_registry_path, 'w', encoding='utf-8') as f:
                    json.dump(environment_images_registry, f, ensure_ascii=False, indent=4)

            print(f"✅ Completed environment image generation for {len(environments)} environments.")
        else:
            print("🚀 All environments already have images, skipping environment image generation.")
        return environment_images_registry


    async def generate_images_for_single_environment(
        self,
        environment: EnvironmentInScene,
        style: str,
        spatial_constraints: Optional[str] = None,
    ):
        # Replace / with _ to avoid creating subdirectories
        safe_identifier = environment.identifier_in_scene.replace("/", "_")
        safe_env_id = safe_identifier.replace(' ', '_')
        version_dir = os.path.join(
            self.working_dir, "agentic_memory", "environment_memory", "images",
            safe_env_id, "state_0", "version_0",
        )
        os.makedirs(version_dir, exist_ok=True)
        environment_image_path = os.path.join(version_dir, "environment.png")
        if os.path.exists(environment_image_path):
            pass
        else:
            environment_image_output = await self.environment_image_generator.generate_environment_image(
                environment, style, spatial_constraints=spatial_constraints,
            )
            environment_image_output.save(environment_image_path)

        self.environment_image_events[environment.idx].set()

        print(f"☑️ Completed environment image generation for {environment.identifier_in_scene}.")

        return {
            environment.identifier_in_scene: {
                "path": environment_image_path,
                "description": f"A wide establishing shot of the environment: {environment.identifier_in_scene}. {environment.static_features} {environment.state_description}",
            }
        }


    def _save_storyboard(self, shot_descriptions: List) -> None:
        """Persist the current storyboard state (with updated state maps) to disk."""
        storyboard_path = os.path.join(self.working_dir, "storyboard.json")
        try:
            with open(storyboard_path, "w", encoding="utf-8") as f:
                json.dump(
                    [
                        self._shot_description_dump_for_active_profile(sd)
                        for sd in shot_descriptions
                    ],
                    f, ensure_ascii=False, indent=4,
                )
        except Exception as e:
            logging.warning(f"Failed to save storyboard: {e}")

    def _clear_initial_storyboard_planning_fields(
        self,
        storyboard: List[ShotBriefDescription],
    ) -> bool:
        """Remove planning fields from the initialization storyboard.

        Agentic memory owns these fields. Cached storyboard.json files may
        contain state maps or env_idx from a previous run, and older storyboard
        prompts could emit them directly. Before memory initialization, clear
        them so shot 0 and future shots are planned only by the agentic memory
        planner. cam_idx is also cleared because it is a legacy storyboard
        field that the current I2V path does not use.
        """
        changed = False
        for shot in storyboard:
            if getattr(shot, "cam_idx", None) is not None:
                shot.cam_idx = None
                changed = True
            if getattr(shot, "env_idx", None) is not None:
                shot.env_idx = None
                changed = True
            if getattr(shot, "visible_character_idxs", None):
                shot.visible_character_idxs = []
                changed = True
            if getattr(shot, "noteworthy_idxs", None):
                shot.noteworthy_idxs = []
                changed = True
            for field in (
                "character_state_map",
                "env_state_map",
                "noteworthy_state_map",
            ):
                if getattr(shot, field, None) is not None:
                    setattr(shot, field, None)
                    changed = True
        return changed

    async def design_storyboard(
        self,
        script: str,
        characters: List[CharacterInScene],
        environments: Optional[List[EnvironmentInScene]] = None,
        user_requirement: str = None,
        preplanned_storyboard: Optional[List[ShotBriefDescription]] = None,
    ):
        storyboard_path = os.path.join(self.working_dir, "storyboard.json")
        if os.path.exists(storyboard_path):
            with open(storyboard_path, 'r', encoding='utf-8') as f:
                storyboard = json.load(f)
            storyboard = [ShotBriefDescription.model_validate(shot) for shot in storyboard]
            resume_state = prepare_resume_checkpoint(
                self.working_dir,
                storyboard,
                preplanned_storyboard,
                video_validator=validate_video_file,
            )
            if resume_state is not None:
                archive_path = quarantine_incomplete_suffix(
                    self.working_dir,
                    resume_state.next_shot_idx,
                )
                storyboard = [
                    ShotBriefDescription.model_validate(shot)
                    for shot in resume_state.storyboard
                ]
                self._shot_resume_state = resume_state
                if not self.agentic_memory_manager.restore_completed_registry_snapshot(
                    resume_state.completed_shot_idx
                ):
                    raise RuntimeError(
                        "Validated shot resume checkpoint could not restore its "
                        f"registry snapshot for shot {resume_state.completed_shot_idx}."
                    )
                self._save_storyboard(storyboard)
                print(
                    f"🔁 Loaded shot-level resume checkpoint through shot "
                    f"{resume_state.completed_shot_idx}."
                )
                if archive_path is not None:
                    print(
                        "📦 Archived non-checkpointed retry suffix to "
                        f"{archive_path}."
                    )
            else:
                require_safe_retry_state(
                    self.working_dir,
                    resume_state=resume_state,
                )
            if resume_state is None and self._clear_initial_storyboard_planning_fields(storyboard):
                self._save_storyboard(storyboard)
                print("🧹 Cleared cached memory planning fields from initial storyboard.")
            print(f"🚀 Loaded {len(storyboard)} shot brief descriptions from existing file.")
        else:
            print(f"📋 Using {len(preplanned_storyboard)} preplanned storyboard shot descriptions.")
            storyboard = [
                shot if isinstance(shot, ShotBriefDescription)
                else ShotBriefDescription.model_validate(shot)
                for shot in preplanned_storyboard
            ]
            self._clear_initial_storyboard_planning_fields(storyboard)
            with open(storyboard_path, 'w', encoding='utf-8') as f:
                json.dump(
                    [
                        self._shot_description_dump_for_active_profile(shot)
                        for shot in storyboard
                    ],
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
            print(f"✅ Saved preplanned storyboard to {storyboard_path}.")

        for shot_brief_description in storyboard:
            self.shot_desc_events[shot_brief_description.idx] = asyncio.Event()

        return storyboard



    def _shot_decomposition_signature(
        self,
        shot_brief_description: ShotBriefDescription,
        planned_memory_state_context: Dict,
        interactive_user_edits: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        long_shot_generation = self._is_long_shot_description(shot_brief_description)
        payload = {
            "prompt_version": self._decomposition_prompt_version(shot_brief_description),
            "idx": shot_brief_description.idx,
            "is_last": shot_brief_description.is_last,
            "cam_idx": shot_brief_description.cam_idx,
            "env_idx": shot_brief_description.env_idx,
            "visual_desc": shot_brief_description.visual_desc,
            "audio_desc": shot_brief_description.audio_desc or "",
            "visible_character_idxs": list(getattr(shot_brief_description, "visible_character_idxs", []) or []),
            "character_state_map": getattr(shot_brief_description, "character_state_map", None) or {},
            "env_state_map": getattr(shot_brief_description, "env_state_map", None) or {},
            "noteworthy_idxs": list(getattr(shot_brief_description, "noteworthy_idxs", []) or []),
            "noteworthy_state_map": getattr(shot_brief_description, "noteworthy_state_map", None) or {},
            "planned_memory_state_context": planned_memory_state_context,
            "interactive_user_edits": interactive_user_edits or [],
        }
        if long_shot_generation:
            payload.update({
                "duration_sec": getattr(shot_brief_description, "duration_sec", 5),
                "source_clip_indices": list(getattr(shot_brief_description, "source_clip_indices", []) or []),
                "source_time_segments": list(getattr(shot_brief_description, "source_time_segments", []) or []),
                "long_shot_reason": getattr(shot_brief_description, "long_shot_reason", None),
            })
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _is_long_shot_description(shot_description) -> bool:
        source_clip_indices = list(getattr(shot_description, "source_clip_indices", []) or [])
        return len(source_clip_indices) > 1 or int(getattr(shot_description, "duration_sec", 5) or 5) > 5

    def _decomposition_prompt_version(self, shot_description) -> str:
        if self._is_long_shot_description(shot_description):
            version = self.LONG_SHOT_DECOMPOSITION_PROMPT_VERSION
        else:
            version = self.DECOMPOSITION_PROMPT_VERSION
        if self.interactive_benchmark_generation:
            version = f"{version}_interactive_v2_active_edits"
        return version

    def _invalidate_shot_generation_cache(self, shot_idx: int, reason: str) -> None:
        shot_dir = os.path.join(self.working_dir, "shots", str(shot_idx))
        if not os.path.isdir(shot_dir):
            return
        filenames = [
            "first_frame.png",
            "first_frame_selector_output.json",
            "first_frame_candidate_pool.json",
            "first_frame_prompt.txt",
            "video.mp4",
            "voice_usage.json",
        ]
        for filename in filenames:
            path = os.path.join(shot_dir, filename)
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    logging.warning("Failed to invalidate %s: %s", path, e)
        for filename in os.listdir(shot_dir):
            if filename.startswith("first_frame_mosaic_panel_") and filename.endswith(".png"):
                path = os.path.join(shot_dir, filename)
                try:
                    os.remove(path)
                except Exception as e:
                    logging.warning("Failed to invalidate %s: %s", path, e)
        memory_dir = os.path.join(shot_dir, "memory")
        if os.path.isdir(memory_dir):
            try:
                shutil.rmtree(memory_dir)
            except Exception as e:
                logging.warning("Failed to invalidate %s: %s", memory_dir, e)
        for filename in ("final_video.mp4", "final_video_with_refs.mp4"):
            path = os.path.join(self.working_dir, filename)
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    logging.warning("Failed to invalidate %s: %s", path, e)
        logging.info("Invalidated generated artifacts for shot %d: %s", shot_idx, reason)


    async def _build_causal_next_shot_visual_preview(
        self,
        *,
        current_shot_description: ShotDescription,
        storyboard: List[ShotBriefDescription],
    ) -> Optional[str]:
        """Return safe next-shot context using only edits active *now*.

        An edit scheduled immediately before shot N+1 is deliberately excluded
        while writer and verifier process shot N. Once an edit has become active, Gemini
        rewrites the following shot so the memory models can see that the
        edited state remains continuity-relevant without reading any later
        user event.
        """
        current_idx = int(current_shot_description.idx)
        next_idx = current_idx + 1
        if (
            not self.interactive_benchmark_generation
            or next_idx >= len(storyboard)
        ):
            return None

        next_brief = storyboard[next_idx]
        active_edits = self._active_interactive_edits_for_shot(current_idx)
        if not active_edits:
            preview_visual_desc = str(next_brief.visual_desc or "")
        else:
            planned_context = (
                self.agentic_memory_manager.build_planned_memory_state_context(
                    next_brief
                )
            )
            preview = await self.storyboard_artist.decompose_visual_description(
                shot_brief_desc=next_brief,
                prev_visual_desc=current_shot_description.visual_desc,
                next_visual_desc=None,
                planned_memory_states_str=planned_context.get("text", ""),
                retry_timeout=120,
                structured_state_features=self.enable_structured_state_features,
                long_shot_generation=self._is_long_shot_description(next_brief),
                interactive_benchmark_generation=True,
                interactive_user_edits=active_edits,
            )
            preview_visual_desc = str(preview.visual_desc or "")

        audit_path = os.path.join(
            self.working_dir,
            "shots",
            str(current_idx),
            "memory",
            "causal_next_shot_preview.json",
        )
        os.makedirs(os.path.dirname(audit_path), exist_ok=True)
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "schema_version": 1,
                    "current_shot_idx": current_idx,
                    "next_shot_idx": next_idx,
                    "prompt_version": "gemini_causal_next_preview_v1",
                    "active_edits_through_current_shot": active_edits,
                    "excluded_edits_arriving_before_next_shot": (
                        self._interactive_edits_for_shot(next_idx)
                    ),
                    "source_next_visual_desc": str(next_brief.visual_desc or ""),
                    "preview_visual_desc": preview_visual_desc,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        return preview_visual_desc


    async def decompose_visual_description_for_single_shot_brief_description(
        self,
        shot_brief_description: ShotBriefDescription,
        prev_visual_desc: Optional[str] = None,
        next_visual_desc: Optional[str] = None,
        interactive_user_edits: Optional[List[Dict[str, Any]]] = None,
    ):
        shot_description_path = os.path.join(self.working_dir, "shots", f"{shot_brief_description.idx}", "shot_description.json")
        shot_description_profile_path = os.path.join(self.working_dir, "shots", f"{shot_brief_description.idx}", "shot_description_prompt_profile.json")
        os.makedirs(os.path.dirname(shot_description_path), exist_ok=True)
        current_profile = self._decomposition_prompt_version(shot_brief_description)
        long_shot_generation = self._is_long_shot_description(shot_brief_description)
        planned_memory_state_context = self.agentic_memory_manager.build_planned_memory_state_context(
            shot_brief_description
        )
        planned_memory_states_str = planned_memory_state_context.get("text", "")
        current_signature = self._shot_decomposition_signature(
            shot_brief_description,
            planned_memory_state_context,
            interactive_user_edits=interactive_user_edits,
        )

        cached_profile = None
        cached_signature = None
        if os.path.exists(shot_description_profile_path):
            try:
                with open(shot_description_profile_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    cached_profile = meta.get("frame_mode")
                    cached_signature = meta.get("decomposition_signature")
            except Exception:
                cached_profile = None
                cached_signature = None

        base_profile_matches = (
            cached_profile == current_profile
            and cached_signature == current_signature
        )
        can_reuse_cached_description = (
            os.path.exists(shot_description_path) and base_profile_matches
        )

        if can_reuse_cached_description:
            with open(shot_description_path, 'r', encoding='utf-8') as f:
                shot_description = ShotDescription.model_validate(json.load(f))
            print(f"🚀 Loaded shot {shot_brief_description.idx} description from existing file.")
        else:
            shot_dir = os.path.dirname(shot_description_path)
            stale_artifacts_exist = any(
                os.path.exists(os.path.join(shot_dir, filename))
                for filename in (
                    "first_frame.png",
                    "first_frame_selector_output.json",
                    "first_frame_candidate_pool.json",
                    "video.mp4",
                )
            )
            if os.path.exists(shot_description_path):
                print(
                    f"🔁 Re-decomposing shot {shot_brief_description.idx} because "
                    f"decomposition planning changed."
                )
            if os.path.exists(shot_description_path) or stale_artifacts_exist:
                self._invalidate_shot_generation_cache(
                    shot_brief_description.idx,
                    "decomposition signature changed",
                )
            shot_description = await self.storyboard_artist.decompose_visual_description(
                shot_brief_desc=shot_brief_description,
                prev_visual_desc=prev_visual_desc,
                next_visual_desc=next_visual_desc,
                planned_memory_states_str=planned_memory_states_str,
                retry_timeout=120,
                structured_state_features=self.enable_structured_state_features,
                long_shot_generation=long_shot_generation,
                interactive_benchmark_generation=self.interactive_benchmark_generation,
                interactive_user_edits=interactive_user_edits or [],
            )
            with open(shot_description_path, 'w', encoding='utf-8') as f:
                json.dump(
                    self._shot_description_dump_for_active_profile(shot_description),
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
            with open(shot_description_profile_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "frame_mode": current_profile,
                        "decomposition_signature": current_signature,
                        "planned_memory_state_context": planned_memory_state_context,
                        "interactive_user_edits": interactive_user_edits or [],
                    },
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
            print(f"✅ Decomposed visual description for shot {shot_brief_description.idx} and saved to {shot_description_path}.")

        self.shot_desc_events[shot_brief_description.idx].set()

        self.frame_events[shot_brief_description.idx] = {
            "first_frame": asyncio.Event(),
        }

        self.agentic_memory_events[shot_brief_description.idx] = asyncio.Event()

        return shot_description
