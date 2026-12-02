#!/usr/bin/env python3
"""Merge a Qwen3-VL PEFT LoRA into a self-contained serving checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


PROBE_MODULE = "model.language_model.layers.0.self_attn.q_proj"


def _is_weight_artifact(path: Path) -> bool:
    return (
        path.name.endswith((".safetensors", ".bin", ".pt", ".pth"))
        or path.name in {
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        }
    )


def _copy_base_metadata(base_model: Path, output_dir: Path) -> list[str]:
    copied: list[str] = []
    for source in sorted(base_model.iterdir()):
        if not source.is_file() or _is_weight_artifact(source):
            continue
        shutil.copy2(source, output_dir / source.name, follow_symlinks=True)
        copied.append(source.name)
    return copied


def _resolve_module(model: torch.nn.Module, dotted_name: str) -> torch.nn.Module:
    current = model
    for part in dotted_name.split("."):
        current = getattr(current, part)
    return current


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--adapter-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    base_model = args.base_model.resolve()
    adapter_dir = args.adapter_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output_dir}")
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"missing adapter weights under {adapter_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as staging:
        temp_dir = Path(staging) / "model"
        temp_dir.mkdir()
        _merge(base_model, adapter_dir, output_dir, temp_dir)
        temp_dir.rename(output_dir)


def _merge(base_model: Path, adapter_dir: Path, output_dir: Path, temp_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": "cpu"},
        trust_remote_code=True,
    )
    base_probe = _resolve_module(model, PROBE_MODULE).weight.detach().float().clone()
    peft_model = PeftModel.from_pretrained(
        model, adapter_dir, is_trainable=False
    )
    merged_model = peft_model.merge_and_unload(safe_merge=True)
    merged_probe = _resolve_module(merged_model, PROBE_MODULE).weight.detach().float()
    probe_delta = (merged_probe - base_probe).abs()
    max_abs_diff = float(probe_delta.max())
    mean_abs_diff = float(probe_delta.mean())
    del base_probe, merged_probe, probe_delta
    if max_abs_diff == 0.0:
        raise RuntimeError("LoRA merge produced no change in the probe weight")

    merged_model.save_pretrained(
        temp_dir,
        safe_serialization=True,
        max_shard_size="5GB",
    )
    copied_metadata = _copy_base_metadata(base_model, temp_dir)
    report = {
        "base_model": str(base_model),
        "adapter_dir": str(adapter_dir),
        "output_dir": str(output_dir),
        "merge_method": "peft.merge_and_unload",
        "safe_merge": True,
        "dtype": "bfloat16",
        "probe_module": PROBE_MODULE,
        "probe_max_abs_diff_from_base": max_abs_diff,
        "probe_mean_abs_diff_from_base": mean_abs_diff,
        "metadata_copied_from_base": copied_metadata,
    }
    (temp_dir / "lora_merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
