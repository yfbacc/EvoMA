"""Verify the scripts, edit schedules and initial references in both EvoVideoBench suites."""

import json
import struct
from pathlib import Path

if __package__:
    from .bundle import checked_path
else:
    from bundle import checked_path

ROOT = Path(__file__).resolve().parent
EXPECTED = {"long": (32, 384, 141, 245, 0), "interactive": (20, 240, 74, 122, 60)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_suite(suite):
    root = ROOT / suite
    manifest = json.loads((root / "manifest.json").read_text())
    cases = manifest["cases"]
    assets = {a["path"]: a for a in manifest["assets"]}
    ids = [r["id"] for r in cases]
    require(len(assets) == len(manifest["assets"]), "Duplicate reference image path")
    prefix = "t2v_mem" if suite == "long" else "t2v_stream_edit"
    expected_ids = [f"{prefix}_{number:03d}" for number in range(1, EXPECTED[suite][0] + 1)]
    require(ids == expected_ids, f"{suite} case IDs must follow the appendix numbering")
    seen, entity_ids = set(), set()
    for case in cases:
        path = checked_path(root, case["entities"], case["entities_sha256"])
        entities = json.loads(path.read_text())
        require(entities["case_id"] == case["id"], f"Invalid case in {path}")
        for entity in entities["entities"]:
            eid = entity["id"]
            require(eid not in entity_ids, f"Repeated entity {eid}")
            entity_ids.add(eid)
            views = {"front", "side", "back"} if entity["kind"] == "character" else {"primary"}
            require(views == set(entity["references"]), f"Invalid reference views for {eid}")
            for view, ref in entity["references"].items():
                refpath = ref["path"]
                asset = assets[refpath]
                require(asset["view"] == view and asset["entity_id"] == eid, f"Wrong view/owner for {refpath}")
                path = checked_path(root, refpath, asset["sha256"])
                with path.open("rb") as handle:
                    header = handle.read(24)
                require(header.startswith(b"\x89PNG\r\n\x1a\n") and struct.unpack(">II", header[16:24])
                        == (asset["width"], asset["height"]), f"Unexpected PNG dimensions for {refpath}")
                seen.add(refpath)
    require(seen == set(assets), "Unreferenced image in manifest")
    schedules = []
    for language in ("en", "zh"):
        scripts = json.loads((root / f"benchmark_{language}.json").read_text())["scripts"]
        require([s["id"] for s in scripts] == ids, "Script IDs differ from the reference bundle")
        edits = {}
        for s, case in zip(scripts, cases):
            count = s["shots_per_script"]
            require(count == case["shots"] and count * s["shot_duration_sec"] == case["duration_sec"],
                    f"Invalid shot count/timing for {s['id']}")
            boundaries = [(e["edit_id"], e["apply_before_shot_idx"]) for e in s.get("interactive_edits", [])]
            require(all(0 <= i < count for _, i in boundaries), f"Invalid edit boundary for {s['id']}")
            edits[s["id"]] = boundaries
        schedules.append(edits)
    require(schedules[0] == schedules[1], "Bilingual edit schedules differ")
    counts = (len(cases), sum(r["shots"] for r in cases), len(entity_ids), len(assets),
              sum(len(e) for e in schedules[0].values()))
    require(counts == EXPECTED[suite], f"Unexpected counts for {suite}: {counts}")
    if suite == "long":
        require([r["shots"] for r in cases] == [8] * 8 + [12] * 16 + [16] * 8,
                "Long shot counts differ from Appendix C, Table 6")
    return counts


if __name__ == "__main__":
    for name in EXPECTED:
        counts = validate_suite(name)
        print(f"{name}: {counts[0]} cases, {counts[1]} shots, {counts[2]} initial entities, "
              f"{counts[3]} verified images, {counts[4]} edits.")
