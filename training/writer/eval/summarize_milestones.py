"""Summarize raw-baseline and every-five-step writer dev validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from training.writer.contracts import (
    JUDGED_CATEGORIES,
)
from training.writer.eval.dev_records import (
    CONTRACT_KEYS,
    _load_condition,
)
from training.writer.eval.dev_metrics import (
    _condition_summary,
    _paired,
)


def build_summary(
    root: Path, cache_dir: Path, *, through_step: int, seed: int,
) -> dict[str, Any]:
    if through_step < 5 or through_step > 60 or through_step % 5:
        raise ValueError("through_step must be one of 5, 10, ..., 60")
    names = ("raw",) + tuple(
        f"step_{step}" for step in range(5, through_step + 1, 5)
    )
    summaries: dict[str, dict[str, Any]] = {}
    sample_metrics: dict[str, dict[str, dict[str, float]]] = {}
    contract: dict[str, Any] | None = None
    canonicalized = 0
    for name in names:
        metadata, groups, changed = _load_condition(root / name, cache_dir=cache_dir)
        invariant = {key: metadata[key] for key in CONTRACT_KEYS}
        if contract is None:
            contract = invariant
        elif invariant != contract:
            raise RuntimeError(f"evaluation contract mismatch for {name}")
        item = _condition_summary(groups)
        sample_metrics[name] = item.pop("sample_metrics")
        summaries[name] = item
        canonicalized += changed
        (root / name / "_SUCCESS").write_text("complete\n", encoding="utf-8")

    comparisons: dict[str, Any] = {}
    for candidate_index, candidate in enumerate(names[1:], start=1):
        for reference in names[:candidate_index]:
            comparisons[f"{candidate}_vs_{reference}"] = _paired(
                sample_metrics[reference], sample_metrics[candidate],
                seed=seed + 1000 * candidate_index,
            )
    return {
        "schema_version": 1,
        "experiment": "evoma_writer_grpo",
        "split": "dev",
        "test_split_evaluated": False,
        "through_step": through_step,
        "contract": contract,
        "judge_cache_dir": str(cache_dir.resolve()),
        "canonicalized_trajectory_count": canonicalized,
        "conditions": summaries,
        "paired_comparisons": comparisons,
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def render_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        f"# Qwen3-VL-8B writer dev comparison through step {summary['through_step']}",
        "",
        "Fixed 31-prompt dev split, per-sample seed, N=8, raw 8B baseline, "
        "direct writer, frozen raw-base retriever, and semantic judge. Test is not evaluated.",
        "",
        "| Condition | Reward | Full AND | Raw exact | Executed exact | Signal groups | Policy valid |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary["conditions"].items():
        lines.append(
            f"| {name} | {_fmt(item['reward'])} | {_fmt(item['full_reward'])} | "
            f"{_fmt(item['raw_writer_exact'])} | {_fmt(item['executed_exact'])} | "
            f"{item['signal_group_count']}/31 | {_fmt(item['policy_valid'])} |"
        )
    lines.extend([
        "", "## Paired comparisons", "",
        "| Comparison | Reward delta [95% CI] | Raw exact delta | Executed exact delta |",
        "|---|---:|---:|---:|",
    ])
    for name, item in summary["paired_comparisons"].items():
        reward = item["reward"]
        ci = reward["bootstrap_95_ci"]
        lines.append(
            f"| {name} | {reward['delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
            f"{item['raw_exact']['delta']:+.4f} | "
            f"{item['executed_exact']['delta']:+.4f} |"
        )
    lines.extend(["", "## Category details", "",
                  "| Condition | Category | Update reward/raw/executed | Preservation reward/raw/executed |",
                  "|---|---|---:|---:|"])
    for name, condition in summary["conditions"].items():
        for category in JUDGED_CATEGORIES:
            item = condition["categories"][category]
            update, preserve = item["update"], item["preservation"]
            lines.append(
                f"| {name} | {category} | {_fmt(update['signed_reward'])}/"
                f"{_fmt(update['raw_exact'])}/{_fmt(update['executed_exact'])} | "
                f"{_fmt(preserve['signed_reward'])}/{_fmt(preserve['raw_exact'])}/"
                f"{_fmt(preserve['executed_exact'])} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--judge-cache-dir", type=Path, required=True)
    parser.add_argument("--through-step", type=int, required=True)
    parser.add_argument("--seed", type=int, default=4242)
    args = parser.parse_args()
    summary = build_summary(
        args.root, args.judge_cache_dir,
        through_step=args.through_step, seed=args.seed,
    )
    stem = f"summary_through_step_{args.through_step}"
    text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    markdown = render_markdown(summary)
    (args.root / f"{stem}.json").write_text(text, encoding="utf-8")
    (args.root / f"{stem}.md").write_text(markdown, encoding="utf-8")
    (args.root / "latest_summary.json").write_text(text, encoding="utf-8")
    (args.root / "latest_summary.md").write_text(markdown, encoding="utf-8")
    (args.root / f"_SUMMARY_SUCCESS_{args.through_step}").write_text(
        "complete\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
