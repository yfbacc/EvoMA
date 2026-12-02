"""Prompt-compilation-only production mode.

This mode deliberately inherits the baseline media generation and memory
orchestration. It compiles each final video prompt exactly once and does not
install image adapters, review candidates, sample videos, or regenerate media.
"""

import json
from datetime import datetime
from pathlib import Path

from pipelines.generation import EvoMAGenerationPipeline
from production_quality.config import (
    PROMPT_ONLY_MODE,
    PROMPT_ONLY_VERSION,
    output_directory,
    public_config,
    quality_mode,
)
from production_quality.engine import (
    COMPILE_RULES,
    QualityEngine,
    QualityFailure,
    digest,
    file_digest,
    write_json,
)


class PromptOnlyGenerationPipeline(EvoMAGenerationPipeline):
    """Compile structured video prompts without quality review or retries."""

    def __init__(self, *args, quality_config, working_dir, **kwargs):
        if quality_mode(quality_config) != PROMPT_ONLY_MODE:
            raise ValueError("PromptOnlyGenerationPipeline requires mode=prompt_only")
        working_dir = output_directory(working_dir, quality_config)
        super().__init__(*args, working_dir=working_dir, **kwargs)
        self.prompt_compiler = QualityEngine(self.chat_model)
        self.quality_config_signature = digest(public_config(quality_config))
        source_paths = [
            Path(__file__),
            Path(__file__).with_name("engine.py"),
            Path(__file__).with_name("prompts.py"),
        ]
        self.prompt_only_source_signature = digest(
            {path.name: file_digest(path) for path in source_paths}
        )
        self._source_script = ""
        self._source_shots = {}

    @staticmethod
    def _serialize_signature_value(value):
        if hasattr(value, "model_dump"):
            return PromptOnlyGenerationPipeline._serialize_signature_value(
                value.model_dump(mode="json")
            )
        if isinstance(value, dict):
            return {
                key: PromptOnlyGenerationPipeline._serialize_signature_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [
                PromptOnlyGenerationPipeline._serialize_signature_value(item)
                for item in value
            ]
        if isinstance(value, str) and len(value) < 4096 and "\n" not in value:
            try:
                path = Path(value)
                if path.is_file():
                    return {"path": value, "sha256": file_digest(path)}
            except OSError:
                pass
        return value

    async def _run_pipeline(self, **kwargs):
        root = Path(self.working_dir)
        payload = {key: value for key, value in kwargs.items() if key != "timer"}
        signature = digest(
            {
                "inputs": self._serialize_signature_value(payload),
                "config": self.quality_config_signature,
                "version": PROMPT_ONLY_VERSION,
                "source": self.prompt_only_source_signature,
                "rules": COMPILE_RULES,
            }
        )
        manifest = root / "prompt_only_manifest.json"
        source_upgrade_marker = root / "prompt_only_source_upgrade.json"
        source_upgrades = []
        if manifest.exists():
            existing_manifest = json.loads(manifest.read_text(encoding="utf-8"))
            source_upgrades = list(existing_manifest.get("source_upgrades") or [])
            if existing_manifest["signature"] != signature:
                marker = (
                    json.loads(source_upgrade_marker.read_text(encoding="utf-8"))
                    if source_upgrade_marker.is_file()
                    else {}
                )
                authorized = (
                    marker.get("from_signature") == existing_manifest["signature"]
                    and marker.get("to_source_signature")
                    == self.prompt_only_source_signature
                    and marker.get("reason")
                )
                if not authorized:
                    raise QualityFailure(
                        "Prompt-only inputs/config or source changed. Choose a new "
                        "working_dir, or provide an explicit source-upgrade marker "
                        "for a validated shot-level resume."
                    )
                source_upgrades.append(
                    {
                        "from_signature": existing_manifest["signature"],
                        "to_signature": signature,
                        "to_source_signature": self.prompt_only_source_signature,
                        "reason": marker["reason"],
                        "applied_at": datetime.now().isoformat(),
                    }
                )
                marker["consumed"] = True
                marker["to_signature"] = signature
                marker["consumed_at"] = datetime.now().isoformat()
                write_json(source_upgrade_marker, marker)
        else:
            if any(root.rglob("video.mp4")) or (root / "storyboard.json").exists():
                raise QualityFailure(
                    "Existing artifacts without prompt-only manifest; choose a fresh working_dir"
                )
        manifest_payload = {
            "version": PROMPT_ONLY_VERSION,
            "signature": signature,
            "source_signature": self.prompt_only_source_signature,
            "memory_policy": "unchanged",
            "generation_policy": "compile_video_prompt_once",
            "source_upgrades": source_upgrades,
            "status": "running",
        }
        write_json(manifest, manifest_payload)
        try:
            result = await super()._run_pipeline(**kwargs)
        except Exception:
            write_json(
                manifest,
                {
                    **manifest_payload,
                    "status": "stopped",
                },
            )
            raise
        write_json(
            manifest,
            {
                **manifest_payload,
                "status": "complete",
                "initialization_only": bool(
                    kwargs.get("stop_after_initial_memory_bank", False)
                ),
            },
        )
        return result

    async def design_storyboard(
        self,
        script,
        characters,
        environments=None,
        user_requirement=None,
        preplanned_storyboard=None,
    ):
        board = await super().design_storyboard(
            script,
            characters,
            environments,
            user_requirement,
            preplanned_storyboard,
        )
        self._source_script = script
        self._source_shots = {shot.idx: shot.visual_desc for shot in board}
        return board

    def _script_context(self, shot):
        return {
            "original_script": self._source_script,
            "original_shot_description": self._source_shots.get(
                shot.idx, shot.visual_desc
            ),
            "shot_idx": shot.idx,
            "script_shots": [
                {"idx": idx, "visual_desc": text}
                for idx, text in self._source_shots.items()
            ],
            "interactive_edits": self._interactive_edits_for_shot(shot.idx),
        }

    async def _prepare_video_prompt(
        self,
        *,
        shot_description,
        prompt,
        reference_image_paths,
    ):
        shot_dir = Path(self.working_dir) / "shots" / str(shot_description.idx)
        shot_dir.mkdir(parents=True, exist_ok=True)
        (shot_dir / "video_prompt_raw.txt").write_text(prompt, encoding="utf-8")

        references = [
            (
                str(path),
                "Accepted first frame: identity, starting state, composition",
            )
            for path in reference_image_paths
        ]
        provider = self.video_generator
        audio_enabled = bool(
            getattr(provider, "supports_audio", False)
            or getattr(provider, "supports_native_voice_control", False)
        )
        duration = getattr(shot_description, "duration_sec", None) or getattr(
            provider, "duration", 5
        )
        context = {
            **self._script_context(shot_description),
            "provider": type(provider).__name__,
            "duration_sec": float(duration),
            "audio_enabled": audio_enabled,
            "first_frame_description": shot_description.first_frame_desc,
            "visual_brief": self._current_style,
        }
        if getattr(provider, "video_prompt_profile", None) == "minimax_h3":
            context["video_prompt_profile"] = "minimax_h3"
            context["h3_mode"] = {0: "T2VA", 1: "I2VA", 2: "FL2VA"}[
                len(references)
            ]

        compiled = await self.prompt_compiler.compile(
            "video",
            prompt,
            context,
            references,
        )
        write_json(
            shot_dir / "video_prompt_compile.json",
            {
                "source_prompt": prompt,
                "prompt": compiled.prompt,
                "format_repaired": compiled.format_repaired,
                "prompt_before_format_repair": (
                    compiled.prompt_before_format_repair
                ),
                "compile_attempts": compiled.compile_attempts,
                "validation_repairs": compiled.validation_repairs,
                "critique": compiled.critique,
                "shot_spec": compiled.shot_spec,
                "review_performed": False,
                "regeneration_enabled": False,
            },
        )
        return compiled.prompt
