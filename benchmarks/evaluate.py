"""Score one generated case with the EvoVideoBench frozen judge protocol."""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from statistics import mean

if __package__:
    from .judge import Judge
else:
    from judge import Judge

ROOT = Path(__file__).resolve().parent
STATE_VERDICTS = {"match", "conflict", "unobservable"}
IDENTITY_VERDICTS = {"match", "mismatch", "unobservable"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def case_rows(path, case_id):
    return [r for r in read(path) if r["case_id"] == case_id]


def question_identity(row):
    return f"T: {row['entity_name']}\nCATEGORY: {row['category']}"


def evaluate_interactive(judge, media, frames, root):
    prompts = read(root / "prompts.json")
    for row in case_rows(root / "state_annotations.json", media["case_id"]):
        shot = row["shot_number"]
        result = judge.ask(prompts[row["category"]], row["text"], [("F", frames[shot])], STATE_VERDICTS)
        yield {
            "method": media["method"], "case_id": media["case_id"], "shot": shot,
            "category": row["category"], "entity_id": row["evaluation_target_id"],
            "edit_id": row["edit_id"], "onset": int(row["is_edit_onset"]), "S": int(result["verdict"] == "match"),
        }


def entity_scores(row, method, domain):
    return {"method": method, "domain": domain, "case_id": row["case_id"],
            "shot": row["shot"], "category": row["category"], "entity_id": row["entity_id"],
            "I": None, "S": None, "pending": 0}


def interactive_identity_rows(stages, shots):
    """Build the identity questions for each entity lifetime (Appendix D.5)."""
    characters = sum(s["category"] == "character" for s in stages)
    objects = sum(s["category"] == "noteworthy" for s in stages)
    for stage in stages:
        category = stage["category"]
        for shot in sorted(shots):
            changes = [edit["text"] for edit in stage["allowed_edit_changes"] if edit["start"] <= shot]
            yield {
                "shot": shot, "case_id": stage["case_id"], "entity_id": stage["entity_id"],
                "entity_name": stage["name"], "category": category,
                "I_required": shot in stage["eligible_shots"], "S_text": None,
                "state_changes": stage["identity_allowed_changes"] + " " + " ".join(changes),
                "located": (category == "character" and characters > 1)
                           or (category == "noteworthy" and (characters > 1 or objects > 1)),
            }


def evaluate_frames(judge, media, frames, root, protocol, stages=None):
    cid = media["case_id"]
    prompts = protocol["first_frame"]
    if stages is None:
        rows = case_rows(root / "first_frame_annotations.json", cid)
        registry = read(root / "entity_registry.json")
    else:
        rows = list(interactive_identity_rows(stages, frames))
        registry = {s["entity_id"]: s for s in stages}
    entities = {r["entity_id"] for r in rows}
    anchors = media["anchors"]
    if set(anchors) != entities:
        raise ValueError("Supply one reviewed anchor entry per registered entity")
    for entity, anchor in anchors.items():
        shot = anchor["shot"]
        if shot is not None and (type(shot) is not int or shot not in frames):
            raise ValueError(f"Set a reviewed one-based anchor shot or null for {entity}")
        if not isinstance(anchor.get("hint"), str):
            raise ValueError(f"Supply a short anchor target hint for {entity}")
        if stages is not None and shot is not None:
            stage = registry[entity]
            if not stage["start_shot"] <= shot <= stage["end_shot"]:
                raise ValueError(f"Anchor outside the annotated lifetime of {entity}")
    roster = [v for v in registry.values() if v["entity_id"] in entities]

    def roster_text(shot):
        if stages is None:
            return json.dumps(roster, ensure_ascii=False)
        fields = ("entity_id", "stable_id", "name", "category", "static_description", "initial_appearance")
        active = [{k: s[k] for k in fields} for s in stages
                  if s["category"] != "environment" and s["start_shot"] <= shot <= s["end_shot"]]
        return json.dumps(active, ensure_ascii=False)

    anchor_locations = {}
    for row in rows:
        out = entity_scores(row, media["method"], "identity" if stages is not None else "first_frame")
        entity, category, shot = row["entity_id"], row["category"], row["shot"]
        anchor = anchors[entity]
        anchor_shot = anchor["shot"]
        assess_i = row["I_required"] and anchor_shot is not None and shot > anchor_shot
        state = row["S_text"]
        if not assess_i and state is None:
            yield out
            continue
        frame = frames[shot]
        target = question_identity(row)
        frame_hint = identity_hint = ""
        if row["located"]:
            record = registry[entity]
            stable_id = record["stable_id"]
            if entity not in anchor_locations:
                if anchor_shot is None:
                    anchor_locations[entity] = {"verdict": "unobservable", "location": "No clear anchor available.",
                                                "reason": "Existing missing-anchor status retained."}
                else:
                    text = (f"TARGET_ID: {stable_id}\nTARGET_NAME: {record['name']}\n"
                            f"TARGET_HINT: {anchor['hint']}\nROSTER: {roster_text(anchor_shot)}")
                    anchor_locations[entity] = judge.ask(prompts["anchor_location"], text,
                                                         [("A", frames[anchor_shot])], STATE_VERDICTS, locate=True)
            location = anchor_locations[entity]
            text = (f"TARGET_ID: {stable_id}\nTARGET_NAME: {record['name']}\nCATEGORY: {category}"
                    f"\nROSTER: {roster_text(shot)}\nA_LOCATION: {location['location']}"
                    f"\nA_ASSIGNMENT_STATUS: {location['verdict']}")
            images = [] if anchor_shot is None else [("A", frames[anchor_shot])]
            presence = judge.ask(prompts["frame_location"], text, images + [("F", frame)], STATE_VERDICTS, locate=True)
            frame_hint = (f"\nTARGET_ID: {stable_id}\nF_LOCATION: {presence['location']}"
                          f"\nF_ASSIGNMENT_STATUS: {presence['verdict']}{protocol['location_hint_rule']}"
                          f"\nF_LOCATION_REASON: {presence['reason']}")
            identity_hint = (f"\nTARGET_ID: {stable_id}\nA_LOCATION: {location['location']}"
                             f"\nF_LOCATION: {presence['location']}\nF_ASSIGNMENT_STATUS: {presence['verdict']}"
                             f"{protocol['location_hint_rule']}\nA_LOCATION_REASON: {location['reason']}"
                             f"\nF_LOCATION_REASON: {presence['reason']}")
        else:
            presence = judge.ask(prompts["presence"], target, [("F", frame)], STATE_VERDICTS)
        visible = presence["verdict"] != "conflict"
        if assess_i:
            text = f"{target}\nANCHOR_TARGET_HINT: {anchor['hint']}\nSTATE_CHANGES: {row['state_changes']}"
            out["I"] = int(visible and judge.ask(prompts[category + "_I"], text + identity_hint,
                           [("A", frames[anchor_shot]), ("F", frame)], IDENTITY_VERDICTS)["verdict"] == "match")
        if state is not None:
            out["S"] = int(visible and judge.ask(prompts[category + "_S"], state + frame_hint,
                           [("F", frame)], STATE_VERDICTS)["verdict"] == "match")
        yield out


def reference_image(path, directory):
    """Apply the reference evaluator's RGB conversion and 512 px longest-edge limit."""
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGB")
    return save_reference(image, directory)


def save_reference(image, directory):
    import hashlib
    from PIL import Image, ImageOps

    if max(image.size) > 512:
        image = ImageOps.contain(image, (512, 512), method=Image.Resampling.LANCZOS)
    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    target = directory / (digest + ".png")
    if not target.exists():
        image.save(target)
    return target


def reference_paths(items, character, directory):
    """Prefer the front view within a character version, then deduplicate pixels."""
    versions = {}
    for item in items:
        versions.setdefault(item["version"], []).append(item)
    paths = set()
    for group in versions.values():
        front = [i for i in group if i["view"] == "front"]
        for item in ((front or group) if character else group):
            path = item["path"]
            paths.add(reference_image(path, directory))
    return sorted(paths)


def evaluate_references(judge, media, linked, root, protocol, directory):
    cid = media["case_id"]
    data = read(root / "cases" / cid / "entities.json")
    canonical = {}
    for entity in data["entities"]:
        view = "front" if entity["kind"] == "character" else "primary"
        path = root / entity["references"][view]["path"]
        canonical[entity["id"]] = reference_image(path, directory)
    for row in case_rows(root / "reference_annotations.json", cid):
        out = entity_scores(row, media["method"], "reference")
        entity, category = row["entity_id"], row["category"]
        refs = reference_paths(linked[row["shot"]].get(entity, []), category == "character", directory)
        anchor = canonical[entity]
        i_scores, s_scores = [], []
        target = question_identity(row)
        for ref in refs:
            same = ref == anchor
            text = target + "\nIGNORE_STATE_FEATURES: " + row["state_changes"]
            i_scores.append(int(same or judge.ask(protocol["reference"][category + "_I"], text,
                                   [("A0", anchor), ("C", ref)], IDENTITY_VERDICTS)["verdict"] == "match"))
            if row["expected"]:
                text = target + "\nEXPECTED:\n" + "\n".join("- " + f for f in row["expected"])
                s_scores.append(int(judge.ask(protocol["reference"][category + "_S"], text,
                                              [("C", ref)], STATE_VERDICTS)["verdict"] == "match"))
        out["I"] = mean(i_scores) if i_scores else 0
        if row["expected"]:
            out["S"] = mean(s_scores) if s_scores else 0
        yield out


def image_path(directory, name):
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Expected PNG: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=["long", "interactive"])
    parser.add_argument("--media", required=True, type=Path)
    parser.add_argument("--domain", choices=["first_frame", "reference", "identity"], default="first_frame")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Reusable local SQLite judge cache")
    args = parser.parse_args()
    if (args.suite, args.domain) in {("interactive", "reference"), ("long", "identity")}:
        parser.error("Use reference for Long or identity for Interactive")
    media = read(args.media)
    root = ROOT / args.suite
    cases = {r["id"]: r for r in read(root / "manifest.json")["cases"]}
    if media["case_id"] not in cases or not media["method"]:
        parser.error("Supply a known case_id and a method name in the media manifest")
    case = cases[media["case_id"]]
    shots = {str(i) for i in range(1, case["shots"] + 1)}
    directory = args.media.resolve().parent
    frames, linked = {}, {}
    if args.domain != "reference":
        if set(media["frames"]) != shots:
            parser.error("Supply a decoded initial PNG frame for every one-based shot")
        frames = {int(s): image_path(directory, f) for s, f in media["frames"].items()}
    else:
        if set(media["references"]) != shots:
            parser.error("Declare each shot's reference use, including an empty object for unused shots")
        entities = {x["id"] for x in read(root / case["entities"])["entities"]}
        for shot, items in media["references"].items():
            if set(items) - entities:
                parser.error(f"Unknown entity assignment in shot {shot}")
            linked[int(shot)] = {}
            for eid, references in items.items():
                linked[int(shot)][eid] = [
                    {"path": image_path(directory, ref["path"]), "version": ref["version"], "view": ref["view"]}
                    for ref in references
                ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = args.cache or args.output.parent / "judge-cache.sqlite"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with Judge(cache) as judge:
        if args.domain == "identity":
            stages = case_rows(root / "identity_stages.json", media["case_id"])
            rows = list(evaluate_frames(judge, media, frames, root, read(ROOT / "long/prompts.json"), stages))
        elif args.suite == "interactive":
            rows = list(evaluate_interactive(judge, media, frames, root))
        elif args.domain == "reference":
            with tempfile.TemporaryDirectory() as tmp:
                rows = list(evaluate_references(judge, media, linked, root, read(root / "prompts.json"), Path(tmp)))
        else:
            rows = list(evaluate_frames(judge, media, frames, root, read(root / "prompts.json")))
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, newline="", encoding="utf-8", delete=False) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(f.name).replace(args.output)
    print(f"Wrote {len(rows)} entity judgments to {args.output}")


if __name__ == "__main__":
    main()
