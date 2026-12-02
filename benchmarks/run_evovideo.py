"""Generate one or more cases using the release inference entry point."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["long", "interactive"], required=True)
    parser.add_argument("--case-id", action="append", help="Repeat to select cases. Default: all.")
    parser.add_argument("--language", choices=["en", "zh"], default="en")
    parser.add_argument("--policy", choices=["base", "grpo"], default="grpo")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "benchmarks" / args.suite / "manifest.json").read_text())
    available = [case["id"] for case in manifest["cases"]]
    cases = args.case_id or available
    invalid = set(cases) - set(available)
    if invalid or len(cases) != len(set(cases)):
        parser.error(f"Unknown or repeated case IDs. Choose from {', '.join(available)}")
    if not args.config.is_file():
        parser.error(f"Configuration does not exist: {args.config}")
    for case_id in cases:
        command = [
            sys.executable, str(ROOT / "generate.py"), "--suite", args.suite,
            "--case-id", case_id, "--language", args.language, "--config",
            str(args.config.resolve()), "--policy", args.policy, "--output-dir", str(args.output_dir.resolve() / case_id),
        ]
        if args.dry_run:
            command.append("--dry-run")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
