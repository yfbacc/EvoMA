"""Load reward-only Gemini reference sets without exposing them to the policy."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from utils.role_names import role_fields
from ..contracts import JUDGED_CATEGORIES as CATEGORIES
from ..judge.semantic_protocol import normalize_feature_set


ALLOWED_TEACHER_FIELDS = {
    "schema_version",
    "sample_id",
    "case_name",
    "shot_idx",
    "next_shot_idx",
    "split",
    "teacher_feature_set",
    "teacher_retriever_plan",
    "teacher_retriever_capture_path",
    "teacher_bank_path",
}


def load_teacher_reference_map(
    path: str | Path,
    *,
    policy_rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return an exact sample-id map used only after frozen retriever.

    The policy rows and teacher rows stay physically separate.  This loader
    validates their one-to-one lineage and returns only normalized semantic
    reference descriptions; teacher plans, actions, paths, and IDs never enter
    writer, verifier and retriever inputs.
    """

    teacher_path = Path(path)
    raw_rows = [
        json.loads(line)
        for line in teacher_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected_ids = [str(row["sample_id"]) for row in policy_rows]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("policy dataset contains duplicate sample_id values")
    if len(raw_rows) != len(expected_ids):
        raise ValueError(
            f"teacher row count {len(raw_rows)} does not match policy row count "
            f"{len(expected_ids)}"
        )

    teacher_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
    metadata: dict[str, tuple[str, int]] = {}
    for index, row in enumerate(raw_rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"teacher row {index} is not an object")
        row = role_fields(row)
        unknown = set(row) - ALLOWED_TEACHER_FIELDS
        if unknown:
            raise ValueError(f"teacher row {index} has unknown fields: {sorted(unknown)}")
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or sample_id in teacher_map:
            raise ValueError(f"invalid or duplicate teacher sample_id: {sample_id!r}")
        if int(row.get("next_shot_idx", -1)) != int(row.get("shot_idx", -1)) + 1:
            raise ValueError(f"{sample_id}: teacher next_shot_idx is not shot_idx + 1")
        feature_set = row.get("teacher_feature_set")
        if not isinstance(feature_set, Mapping) or set(feature_set) != set(CATEGORIES):
            raise ValueError(f"{sample_id}: invalid three-category teacher_feature_set")
        teacher_map[sample_id] = normalize_feature_set(feature_set)
        metadata[sample_id] = (str(row.get("case_name") or ""), int(row["shot_idx"]))

    if set(teacher_map) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(teacher_map))
        extra = sorted(set(teacher_map) - set(expected_ids))
        raise ValueError(f"teacher/policy sample mismatch: missing={missing}, extra={extra}")
    for row in policy_rows:
        sample_id = str(row["sample_id"])
        expected = (str(row.get("case_name") or ""), int(row["shot_idx"]))
        if metadata[sample_id] != expected:
            raise ValueError(
                f"{sample_id}: teacher lineage {metadata[sample_id]} != policy {expected}"
            )
    return copy.deepcopy(teacher_map)
