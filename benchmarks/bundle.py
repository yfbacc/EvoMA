"""Read a portable reference bundle and assemble typed pipeline inputs."""

import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case_ids(root):
    manifest = read_json(Path(root) / "manifest.json")
    return [case["id"] for case in manifest["cases"]]


def checked_path(root, relative, digest):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Asset outside the bundle: {relative}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Asset hash mismatch: {relative}")
    return path


def load_entities(root, case_id):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    entry = next((item for item in manifest["cases"] if item["id"] == case_id), None)
    if entry is None:
        raise KeyError(f"Unknown case {case_id}")
    data = read_json(checked_path(root, entry["entities"], entry["entities_sha256"]))
    digests = {asset["path"]: asset["sha256"] for asset in manifest["assets"]}
    for entity in data["entities"]:
        for ref in entity["references"].values():
            relative = ref["path"]
            ref["path"] = str(checked_path(root, relative, digests[relative]))
    return data


def pipeline_inputs(root, case_id, language, interactive):
    from inputs.t2v_memory_benchmark import load_benchmark_cases
    from interfaces import CharacterInScene, EnvironmentInScene, NoteworthyInScene

    if language not in {"en", "zh"}:
        raise ValueError(f"Unknown language {language}")
    data = load_entities(root, case_id)
    case = load_benchmark_cases(
        Path(root) / f"benchmark_{language}.json",
        script_ids=[case_id],
        enable_interactive_edits=interactive,
    )[0]
    kwargs = {
        "script": case.initial_visible_script if interactive else case.script,
        "user_requirement": case.user_requirement,
        "style": case.style,
        "preplanned_storyboard": case.preplanned_storyboard,
    }
    if interactive:
        kwargs["interactive_edits"] = case.interactive_edits
    for kind, field, registry, model in (
        ("character", "characters", "character_portraits_registry", CharacterInScene),
        ("environment", "environments", "environment_images_registry", EnvironmentInScene),
        ("noteworthy", "noteworthy", "noteworthy_images_registry", NoteworthyInScene),
    ):
        rows = [entity for entity in data["entities"] if entity["kind"] == kind]
        kwargs[field] = [model(**entity["initial_state"]) for entity in rows]
        kwargs[registry] = {
            row["source_identifier"]: (
                row["references"] if kind == "character" else row["references"]["primary"]
            )
            for row in rows
        }
    return kwargs
