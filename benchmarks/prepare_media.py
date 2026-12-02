"""Decode frame zero from each generated shot for EvoVideoBench evaluation."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["long", "interactive"], required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--shots-dir", required=True, type=Path, help="Directory containing 0/video.mp4, 1/video.mp4, ...")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((ROOT / args.suite / "manifest.json").read_text())
    case = next((c for c in manifest["cases"] if c["id"] == args.case_id), None)
    if not case:
        parser.error("Unknown case ID")
    output = args.output_dir
    inputs = [args.shots_dir / str(i) / "video.mp4" for i in range(case["shots"])]
    missing = [p for p in inputs if not p.is_file()]
    if missing:
        parser.error(f"Missing shot video: {missing[0]}")
    destination = output / "media.json"
    if destination.exists():
        parser.error(f"A media manifest already exists at {destination}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    frames = {}
    (output / "frames").mkdir(parents=True, exist_ok=True)
    for shot, source in enumerate(inputs, start=1):
        path = Path("frames") / f"{shot:02d}.png"
        subprocess.run([ffmpeg, "-nostdin", "-threads", "1", "-filter_threads", "1", "-v", "error", "-y", "-i", str(source), "-frames:v", "1",
                        "-pix_fmt", "rgb24", str(output / path)], check=True)
        frames[str(shot)] = path.as_posix()
    data = {"case_id": args.case_id, "method": args.method, "frames": frames}
    if args.suite == "long":
        entities = json.loads((ROOT / "long" / case["entities"]).read_text())["entities"]
        data["anchors"] = {e["id"]: {"shot": "REVIEW", "hint": ""} for e in entities}
    else:
        stages = json.loads((ROOT / "interactive/identity_stages.json").read_text())
        data["anchors"] = {s["entity_id"]: {"shot": "REVIEW", "hint": ""}
                           for s in stages if s["case_id"] == args.case_id}
    destination.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
