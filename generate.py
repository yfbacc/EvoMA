"""Generate a video from a bundled EvoVideoBench case."""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path

import yaml

from utils.role_names import role_fields
from utils.video_prompt import read_repeat_interactive_edits
from benchmarks.interactive import loader as interactive_loader
from benchmarks.long import loader as long_loader

ROOT = Path(__file__).resolve().parent
ENV_VALUE = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def resolve_environment(value):
    """Resolve whole-value placeholders after YAML parsing, keeping keys in memory."""
    if isinstance(value, dict):
        return {key: resolve_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_environment(item) for item in value]
    match = ENV_VALUE.fullmatch(value) if isinstance(value, str) else None
    if match:
        name = match.group(1)
        if not os.environ.get(name):
            raise ValueError(f"Set {name} before starting generation (see .env.example).")
        return os.environ[name]
    return value


def load_config(path, suite, policy):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Inference configuration must be a YAML mapping.")
    if "agentic_memory" in config:
        config["agentic_memory"] = role_fields(config["agentic_memory"])
    input_config = config.get("input")
    if not isinstance(input_config, dict):
        raise ValueError("input must be a YAML mapping.")
    if set(input_config) != {"t2v_memory_benchmark"}:
        raise ValueError("input must contain only t2v_memory_benchmark.")
    options = input_config["t2v_memory_benchmark"]
    if not isinstance(options, dict):
        raise ValueError("input.t2v_memory_benchmark must be a mapping.")
    interactive = suite == "interactive"
    if any(options.get(k) is not interactive for k in ("interactive_generation", "enable_interactive_edits")):
        raise ValueError(f"Choose the {suite} configuration for the {suite} suite.")
    read_repeat_interactive_edits(config)
    if policy == "base":
        memory = config["agentic_memory"]
        memory["writer_chat_model"] = memory["verifier_chat_model"]
        memory["retriever_chat_model"] = memory["verifier_chat_model"]
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("long", "interactive"), required=True, help="Benchmark suite.")
    parser.add_argument("--case-id", required=True, help="Case ID from the selected benchmark suite.")
    parser.add_argument("--language", choices=("en", "zh"), default="en", help="Benchmark script language (default: en).")
    parser.add_argument("--config", type=Path, help="Defaults to the selected suite preset.")
    parser.add_argument("--policy", choices=("base", "grpo"), default="grpo")
    parser.add_argument("--output-dir", type=Path, help="Directory for this generation run.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs offline and print a summary.")
    args = parser.parse_args()
    preset = args.config or ROOT / "configs" / f"{args.suite}.yaml"
    try:
        config = load_config(preset, args.suite, args.policy)
        loader = interactive_loader if args.suite == "interactive" else long_loader
        if args.case_id not in loader.list_cases():
            parser.error(f"Unknown {args.suite} case {args.case_id!r}. See benchmarks/{args.suite}/manifest.json.")
        inputs = loader.longvideogen_inputs(args.case_id, language=args.language)
        workdir = args.output_dir or ROOT / "outputs" / args.suite / args.case_id / args.policy
        summary = {
            "suite": args.suite, "case_id": args.case_id, "language": args.language, "policy": args.policy,
            "shots": len(inputs["preplanned_storyboard"]), "edits": len(inputs.get("interactive_edits", [])),
            "characters": len(inputs["characters"]), "environments": len(inputs["environments"]),
            "objects": len(inputs["noteworthy"]), "references_verified": True,
        }
        if args.dry_run:
            print(json.dumps(summary, ensure_ascii=False))
            return
        config = resolve_environment(config)
    except (KeyError, ValueError, OSError, yaml.YAMLError) as error:
        parser.error(str(error))

    from filelock import FileLock, Timeout
    from pipelines.generation import EvoMAGenerationPipeline

    workdir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(workdir / ".evoma.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        parser.error(f"Another generation process is using {workdir}.")
    try:
        pipeline = EvoMAGenerationPipeline.init_from_config(
            config,
            working_dir=str(workdir.resolve()),
            interactive_benchmark_generation=args.suite == "interactive",
        )
        print(asyncio.run(pipeline(**inputs)))
    finally:
        lock.release()


if __name__ == "__main__":
    main()
