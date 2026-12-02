"""Select the best checkpoint from the explicitly completed milestones."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--eligible-steps", default="5,10,15,20,25",
        help="Comma-separated completed milestone steps eligible for selection",
    )
    args = parser.parse_args()
    summary = json.loads((args.eval_root / "summary.json").read_text(encoding="utf-8"))
    steps = [int(value) for value in args.eligible_steps.split(",") if value]
    if not steps or any(step not in {5, 10, 15, 20, 25} for step in steps):
        raise ValueError("eligible steps must be a non-empty subset of 5,10,15,20,25")
    allowed = {f"step_{step}" for step in steps}
    candidates = [
        row for row in summary["conditions"] if row["condition"] in allowed
    ]
    if {row["condition"] for row in candidates} != allowed:
        raise RuntimeError(f"dev-best selection requires completed steps {steps}")
    best = max(
        candidates,
        key=lambda row: (
            float(row["reward"]), float(row["full_reward_rate"]),
            float(row["schema_valid_rate"]), -int(row["condition"].split("_")[1]),
        ),
    )
    checkpoint = args.run_dir / "checkpoints" / best["condition"]
    if not checkpoint.joinpath("_SUCCESS").is_file():
        raise FileNotFoundError(f"selected checkpoint is incomplete: {checkpoint}")
    payload = {
        "selection_split": "dev",
        "eligible_steps": steps,
        "primary_metric": "reward",
        "tie_breakers": ["full_reward_rate", "schema_valid_rate", "earlier_step"],
        "condition": best["condition"],
        "checkpoint": str(checkpoint.resolve()),
        "metrics": best,
        "test_used_for_selection": False,
    }
    (args.run_dir / "dev_best.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
