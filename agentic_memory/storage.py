"""StorageMixin — JSON persistence for the four memory stores."""

import json
import logging
import os

from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    EnvironmentMemoryEntry,
    NoteworthyMemoryEntry,
    StyleMemoryEntry,
)
from .state_metadata import write_state_metadata_for_entries

logger = logging.getLogger(__name__)

_CLS_MAP = {
    "character": CharacterMemoryEntry,
    "environment": EnvironmentMemoryEntry,
    "style": StyleMemoryEntry,
    "noteworthy": NoteworthyMemoryEntry,
}


class StorageMixin:
    """Persistence helpers — mixed into AgenticMemoryManager."""

    def _registry_path(self, mem_type: str) -> str:
        dirs = {
            "character": self.char_dir,
            "environment": self.env_dir,
            "style": self.style_dir,
            "noteworthy": self.noteworthy_dir,
        }
        return os.path.join(dirs[mem_type], "registry.json")

    def _save_registry(self, mem_type: str) -> None:
        stores = {
            "character": self.character_memory,
            "environment": self.environment_memory,
            "style": self.style_memory,
            "noteworthy": self.noteworthy_memory,
        }
        path = self._registry_path(mem_type)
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
        data = {"entries": entries}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        if mem_type in {"character", "environment", "noteworthy"}:
            write_state_metadata_for_entries(mem_type, stores[mem_type])

    def _load_registry(self, mem_type: str) -> list:
        path = self._registry_path(mem_type)
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [_CLS_MAP[mem_type].model_validate(e) for e in data.get("entries", [])]

    def _load_all(self) -> None:
        self.character_memory = self._load_registry("character")
        self.environment_memory = self._load_registry("environment")
        self.style_memory = self._load_registry("style")
        self.noteworthy_memory = self._load_registry("noteworthy")

    def _save_all(self) -> None:
        for t in ("character", "environment", "style", "noteworthy"):
            self._save_registry(t)
