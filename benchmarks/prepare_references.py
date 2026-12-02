"""Recover the conditioning pixels used in EvoMA's Long keyframe mosaics."""

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

if __package__:
    from .evaluate import save_reference
else:
    from evaluate import save_reference


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def locate(path, shots):
    """Resolve an original path or its corresponding file in a moved run."""
    path = Path(path)
    if path.is_file():
        return path
    for directory in ("shots", "agentic_memory"):
        if directory in path.parts:
            candidate = shots.parent.joinpath(*path.parts[path.parts.index(directory):])
            if candidate.is_file():
                return candidate
    return None


def unpad(tile, candidates):
    """Remove letterboxing only when the source reproduces the actual tile."""
    for path in candidates:
        if path is None:
            continue
        with Image.open(path) as source:
            scaled = ImageOps.contain(source.convert("RGB"), tile.size, method=Image.Resampling.LANCZOS)
        x, y = (tile.width - scaled.width) // 2, (tile.height - scaled.height) // 2
        canvas = Image.new("RGB", tile.size)
        canvas.paste(scaled, (x, y))
        if canvas.tobytes() == tile.tobytes():
            return scaled
    return tile


def collect(shot, entities, root, assets, shots):
    source = read(shot / "first_frame_candidate_pool.json")["round2_multimodal"]["pool"]
    by_text = {r["text"]: r for r in source}
    if len(by_text) != len(source):
        raise ValueError(f"Ambiguous candidate labels in {shot}")
    references = {}
    seen = set()
    pairs = read(shot / "first_frame_selector_output.json")["reference_image_path_and_text_pairs"]
    for path, description in pairs:
        panel_path = locate(path, shots)
        if panel_path is None:
            raise FileNotFoundError(path)
        with Image.open(panel_path) as source_image:
            panel = source_image.convert("RGB")
        labels = [s.split("): ", 1)[1] for s in description.splitlines()[1:] if "): " in s]
        cols, rows = (1 if len(labels) == 1 else 2), (1 if len(labels) <= 2 else 2)
        if not 1 <= len(labels) <= 4 or panel.height <= 64 or panel.width % cols or (panel.height - 64) % rows:
            raise ValueError(f"Unexpected panel layout in {panel_path}")
        width, height = panel.width // cols, (panel.height - 64) // rows
        for index, label in enumerate(labels):
            original = Path(by_text[label]["path"])
            name = re.sub(r"\s+(front|side|back) view$", "", label.split("] ", 1)[-1].split(" - ", 1)[0])
            entity = entities.get(name)
            if entity is None:  # Auxiliary inputs have no benchmark identity.
                continue
            x, y = index % cols * width, 64 + index // cols * height
            tile = panel.crop((x, y, x + width, y + height))
            candidates = [root / r["path"] for r in entity["references"].values()]
            image = unpad(tile, [*candidates, locate(original, shots)])
            result = save_reference(image, assets)
            key = (entity["id"], result)
            if key in seen:
                continue
            seen.add(key)
            is_view = original.stem in ("front", "side", "back")
            references.setdefault(entity["id"], []).append({
                "path": "images/" + result.name,
                "version": str(original.parent if is_view else original),
                "view": original.stem if is_view else "primary",
            })
    return references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--shots-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "long"
    cases = {case["id"]: case for case in read(root / "manifest.json")["cases"]}
    if args.case_id not in cases:
        parser.error("Unknown Long case")
    case = cases[args.case_id]
    entities = {e["source_identifier"]: e for e in read(root / case["entities"])["entities"]}
    dest = args.output_dir / "used-refs.json"
    if dest.exists():
        parser.error(f"Manifest already exists at {dest}")
    assets = args.output_dir / "images"
    assets.mkdir(parents=True, exist_ok=True)
    shots = args.shots_dir.resolve()
    refs = {i + 1: collect(shots / str(i), entities, root, assets, shots) for i in range(case["shots"])}
    # Version IDs distinguish source versions without exposing their local paths.
    versions = {}
    for shot in refs.values():
        for items in shot.values():
            for item in items:
                item["version"] = versions.setdefault(item["version"], str(len(versions)))
    payload = {"method": args.method, "case_id": args.case_id, "references": refs}
    dest.write_text(json.dumps(payload, indent=2) + "\n")
    print(dest)


if __name__ == "__main__":
    main()
