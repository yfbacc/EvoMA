"""InitializerMixin — populate memory stores from pipeline initialization data."""

import logging
import os
import shutil
from datetime import datetime
from typing import Dict, List, Optional

from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    CharacterStateInfo,
    EnvironmentMemoryEntry,
    EnvironmentStateInfo,
    MemoryHistoryRecord,
    NoteworthyMemoryEntry,
    NoteworthyStateInfo,
)
from interfaces.character import CharacterInScene
from interfaces.environment import EnvironmentInScene
from interfaces.noteworthy import NoteworthyInScene
from .state_feature_schema import normalize_character_state_features
from .utils import is_planned_future_noteworthy, sanitize_filename
from .scope_classifier import classify_noteworthy_scope

logger = logging.getLogger(__name__)


class InitializerMixin:
    """Initialization helpers — mixed into AgenticMemoryManager."""

    async def _generate_concise_name(self, raw_description: str) -> str:
        """Use LLM to distill a raw VLM description into a short 2-5 word name."""
        try:
            response = await self.chat_model.ainvoke([
                {"role": "system", "content": (
                    "You are a naming assistant. Given a verbose description of an object, "
                    "character, or scene element, produce a concise name (2-5 words, in the "
                    "same language as the description). Examples:\n"
                    "- 'The woven wicker basket with a single arched handle sitting on grass' → 'Wicker Basket'\n"
                    "- 'Round wicker basket filled with five vivid red poppy flowers and three yellow daisies' → 'Flower Basket'\n"
                    "- 'A large ornate golden mirror hanging on the wall' → 'Golden Mirror'\n"
                    "Return ONLY the concise name, nothing else."
                )},
                {"role": "user", "content": raw_description},
            ])
            name = response.content.strip().strip('"').strip("'")
            if not name or len(name) > 60:
                return raw_description[:60]
            return name
        except Exception as e:
            logger.warning("Concise name generation failed: %s", e)
            return raw_description[:60]

    async def initialize_from_pipeline(
        self,
        characters: List[CharacterInScene],
        character_portraits_registry: Optional[Dict[str, Dict]] = None,
        environments: Optional[List[EnvironmentInScene]] = None,
        environment_images_registry: Optional[Dict[str, Dict[str, str]]] = None,
        noteworthy: Optional[List[NoteworthyInScene]] = None,
        noteworthy_images_registry: Optional[Dict[str, Dict[str, str]]] = None,
        style: str = "",
        script: str = "",
        voice_bank: Optional[Dict[str, str]] = None,
    ) -> None:
        """Populate the four memory stores from pipeline initialization data."""

        if self.character_memory or self.environment_memory or self.style_memory:
            logger.info("Agentic memory already initialized, skipping.")
            return

        # Character Memory (multi-state architecture)
        # Dedupe by identifier — upstream storyboard may contain the same
        # character under multiple CharacterInScene mentions; we only want
        # one CharacterMemoryEntry per unique identifier.
        seen_char_ids: set = set()
        for char in characters:
            identifier = char.identifier_in_scene
            if identifier in seen_char_ids:
                logger.info(
                    "Skipping duplicate character mention for identifier=%r "
                    "(already initialized).", identifier,
                )
                continue
            seen_char_ids.add(identifier)
            state_infos: List[CharacterStateInfo] = []
            portrait_paths: Dict[str, str] = {}
            if character_portraits_registry and identifier in character_portraits_registry:
                reg = character_portraits_registry[identifier]
                source = {k: v for k, v in reg.items()
                          if isinstance(v, dict) and "path" in v}
                if source:
                    version_dir = os.path.join(
                        self.char_dir, "portraits", identifier,
                        "state_0", "version_0",
                    )
                    os.makedirs(version_dir, exist_ok=True)
                    for view, item in source.items():
                        src = item["path"]
                        dst = os.path.join(version_dir, f"{view}.png")
                        if os.path.abspath(src) == os.path.abspath(dst):
                            pass
                        elif os.path.exists(src) and not os.path.exists(dst):
                            shutil.copy2(src, dst)
                        portrait_paths[view] = dst

            state_features = (
                normalize_character_state_features(
                    getattr(char, "state_features", {}),
                    full_dictionary_tracking=getattr(
                        self, "enable_full_dictionary_tracking", True,
                    ),
                )
                if getattr(self, "enable_structured_state_features", False) else {}
            )
            state_infos.append(CharacterStateInfo(
                state_idx=0,
                state_label="Initial appearance",
                state_description=char.state_description,
                original_state_description=char.state_description,
                state_features=state_features,
                original_state_features=dict(state_features),
                portrait_paths=portrait_paths,
                version=0,
                trigger_description=None,
                created_at_shot=0,
                updated_at_shot=0,
            ))

            active = state_infos[0]
            voice_id = voice_bank.get(identifier) if voice_bank else None

            entry = CharacterMemoryEntry(
                entry_id=f"character_{identifier}",
                name=identifier,
                version=0,
                status="active",
                created_at_shot=0,
                updated_at_shot=0,
                description=f"{identifier}: {char.static_features}; {active.state_description}",
                character_idx=char.idx,
                identifier=identifier,
                static_features=char.static_features,
                states=state_infos,
                active_state_idx=0,
                state_description=active.state_description,
                portrait_paths=active.portrait_paths,
                voice_id=voice_id,
                voice_description=char.voice_description,
                voice_sample_path=None,
                voice_created_at_shot=0 if voice_id else None,
                state_label=active.state_label,
                trigger_description=active.trigger_description,
                history=[MemoryHistoryRecord(
                    timestamp=datetime.now().isoformat(),
                    shot_idx=0,
                    event="ADD",
                    prev_value=None,
                    new_value={
                        "states": [s.model_dump() for s in state_infos],
                        "active_state_idx": 0,
                    },
                    reasoning="Initialization from pipeline",
                    source_frames=[],
                )],
                reasoning="Initialization from pipeline",
            )

            self.character_memory.append(entry)

        # Environment Memory (multi-state architecture)
        if environments:
            seen_env_ids: set = set()
            for env in environments:
                identifier = env.identifier_in_scene
                if identifier in seen_env_ids:
                    logger.info(
                        "Skipping duplicate environment mention for "
                        "identifier=%r (already initialized).", identifier,
                    )
                    continue
                seen_env_ids.add(identifier)

                state_infos: List[EnvironmentStateInfo] = []
                image_path: Optional[str] = None
                if environment_images_registry and identifier in environment_images_registry:
                    reg = environment_images_registry[identifier]
                    src = reg.get("path")
                    if src and os.path.exists(src):
                        safe_env_id = identifier.replace(' ', '_')
                        state_dir = os.path.join(
                            self.env_dir, "images", safe_env_id,
                            "state_0", "version_0",
                        )
                        os.makedirs(state_dir, exist_ok=True)
                        dst = os.path.join(state_dir, "environment.png")
                        if not os.path.exists(dst):
                            shutil.copy2(src, dst)
                        image_path = dst

                state_infos.append(EnvironmentStateInfo(
                    state_idx=0,
                    state_label="Initial atmosphere",
                    state_description=env.state_description,
                    original_state_description=env.state_description,
                    state_features={},
                    image_path=image_path,
                    version=0,
                    trigger_description=None,
                    created_at_shot=0,
                    updated_at_shot=0,
                ))
                state_infos[-1].original_state_features = dict(state_infos[-1].state_features)

                active = state_infos[0]

                entry = EnvironmentMemoryEntry(
                    entry_id=f"environment_{identifier}",
                    name=identifier,
                    version=0,
                    status="active",
                    created_at_shot=0,
                    updated_at_shot=0,
                    description=f"{identifier}: {env.static_features}",
                    environment_idx=env.idx,
                    identifier=identifier,
                    location_type=env.location_type,
                    static_features=env.static_features,
                    states=state_infos,
                    active_state_idx=0,
                    state_description=active.state_description,
                    image_path=active.image_path,
                    permanent_changes=[],
                    history=[MemoryHistoryRecord(
                        timestamp=datetime.now().isoformat(),
                        shot_idx=0,
                        event="ADD",
                        prev_value=None,
                        new_value={
                            "states": [s.model_dump() for s in state_infos],
                            "active_state_idx": 0,
                        },
                        reasoning="Initialization from pipeline",
                        source_frames=[],
                    )],
                    reasoning="Initialization from pipeline",
                )
                self.environment_memory.append(entry)

        # Style Memory
        style_entries = await self.style_extractor.extract_style_anchors(
            style=style,
            script=script,
            interactive_benchmark_generation=bool(
                getattr(self, "interactive_benchmark_generation", False)
            ),
        )
        self.style_memory = style_entries

        # Initialize state_0 for opening-shot noteworthy objects.
        if noteworthy:
            seen_note_ids = {entry.identifier for entry in self.noteworthy_memory}
            for item in noteworthy:
                if is_planned_future_noteworthy(item):
                    continue
                identifier = item.identifier_in_scene
                if identifier in seen_note_ids:
                    logger.info(
                        "Skipping duplicate noteworthy item identifier=%r "
                        "(already initialized).", identifier,
                    )
                    continue
                seen_note_ids.add(identifier)

                safe = sanitize_filename(identifier)
                boundary_controls = bool(
                    getattr(self, "enable_noteworthy_boundary_controls", False)
                )
                image_path = None
                if noteworthy_images_registry and identifier in noteworthy_images_registry:
                    state_dir = os.path.join(
                        self.noteworthy_dir, safe, "state_0", "version_0",
                    )
                    os.makedirs(state_dir, exist_ok=True)
                    src = noteworthy_images_registry[identifier].get("path")
                    if src and os.path.exists(src):
                        dst = os.path.join(state_dir, "noteworthy.png")
                        if os.path.abspath(src) == os.path.abspath(dst):
                            pass
                        elif not os.path.exists(dst):
                            shutil.copy2(src, dst)
                        image_path = dst

                state_description = item.state_description or item.static_features
                state_features = {}
                state_kwargs = {}
                if boundary_controls:
                    scope_decision = classify_noteworthy_scope(
                        text=" ".join([
                            item.identifier_in_scene,
                            item.category,
                            item.static_features,
                            state_description,
                            item.narrative_significance,
                        ]),
                        category=item.category,
                        associated_character=item.associated_character,
                        associated_environment=item.associated_environment,
                        state_features=state_features,
                        initialization=True,
                    )
                    state_kwargs.update({
                        "associated_environment": item.associated_environment,
                        "scope_class": scope_decision.scope,
                    })
                state = NoteworthyStateInfo(
                    state_idx=0,
                    state_label="Initial state",
                    state_description=state_description,
                    original_state_description=state_description,
                    state_features=state_features,
                    original_state_features=dict(state_features),
                    image_path=image_path,
                    version=0,
                    created_at_shot=0,
                    updated_at_shot=0,
                    **state_kwargs,
                )
                entry = NoteworthyMemoryEntry(
                    entry_id=f"noteworthy_{safe}",
                    name=identifier,
                    noteworthy_idx=item.idx,
                    identifier=identifier,
                    version=0,
                    status="active",
                    created_at_shot=0,
                    updated_at_shot=0,
                    description=f"{item.static_features}; {state_description}",
                    category=item.category if item.category in {"prop", "trace", "detail"} else "prop",
                    associated_character=item.associated_character,
                    associated_environment=item.associated_environment,
                    states=[state],
                    active_state_idx=0,
                    image_path=image_path,
                    narrative_significance=item.narrative_significance,
                    state_description=state_description,
                    first_appearance_shot=getattr(item, "first_appearance_shot", None),
                    planning_note=item.planning_note,
                    history=[MemoryHistoryRecord(
                        timestamp=datetime.now().isoformat(),
                        shot_idx=0,
                        event="ADD",
                        prev_value=None,
                        new_value={
                            "state_idx": 0,
                            "state_description": state_description,
                            "state_features": state.state_features,
                            "image_path": image_path,
                        },
                        reasoning="Initialization from pipeline",
                        source_frames=[],
                    )],
                    reasoning="Initialization from pipeline",
                )
                self.noteworthy_memory.append(entry)

        self._save_all()
        logger.info(
            "Agentic memory initialized: %d characters, %d environments, "
            "%d styles, %d noteworthy.",
            len(self.character_memory),
            len(self.environment_memory),
            len(self.style_memory),
            len(self.noteworthy_memory),
        )
