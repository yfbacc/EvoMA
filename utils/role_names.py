"""Read schema identifiers from numbered research exports using public role names."""

import os
import re
from collections.abc import Mapping
from typing import Any

_ROLES = {"2": "writer", "3": "verifier", "4": "retriever"}
_NUMBERED_ROLE = re.compile(r"(?<![a-z0-9])stage([234])(?!\d)")
_VERSION_FIELDS = {"variant", "training_contract_version", "parent_training_contract_version", "reward_version"}


def _role_name(name: str) -> str:
    return _NUMBERED_ROLE.sub(lambda match: _ROLES[match[1]], name)


def numbered_name(role: str) -> str:
    """Return the prefix used in historical artifacts and environment settings."""
    for number, name in _ROLES.items():
        if name == role:
            return f"stage{number}"
    return role


def response_token_limit(role: str, default: int) -> int:
    for prefix in (role, numbered_name(role)):
        value = os.getenv(f"{prefix.upper()}_MAX_RESPONSE_TOKENS")
        if value is not None:
            return int(value)
    return default


def role_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Translate schema keys and version tags, preserving paths, IDs and prompt text."""
    result = {}
    for key, value in record.items():
        name = _role_name(key)
        if key in _VERSION_FIELDS and isinstance(value, str):
            value = _role_name(value)
        if name in {"legacy_memory_update_options", "upstream"} and isinstance(value, Mapping):
            value = role_fields(value)
        if name in result and result[name] != value:
            raise ValueError(f"Conflicting historical and public values for {name!r}")
        result[name] = value
    return result
