"""Generate fixed-seed N=8 dev rollouts for raw or one retriever adapter."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from training.shared.actor import TransformersSegmentActor

from ..contracts import CATEGORIES, sanitize_policy_row
from ..runtime.trajectory import execute_group


class _Holder:
    def __init__(self, module: Any) -> None:
        self.module = module


def _load(path: Path) -> list[dict[str, Any]]:
    return [
        sanitize_policy_row(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _seed(base: int, sample_id: str) -> int:
    digest = hashlib.sha256(f"{base}:{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--rollout-n", type=int, default=8)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.rollout_n != 8:
        raise ValueError("formal dev evaluation is fixed to N=8")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard index/count")
    if args.checkpoint and not args.checkpoint.joinpath("_SUCCESS").is_file():
        raise FileNotFoundError("evaluation checkpoint is incomplete")
    device = torch.device("cuda", 0)
    processor = AutoProcessor.from_pretrained(str(args.base_model_path))
    model: Any = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.base_model_path), torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", low_cpu_mem_usage=True,
    ).to(device)
    if args.checkpoint:
        model = PeftModel.from_pretrained(model, str(args.checkpoint), is_trainable=False)
    model.eval()
    rows = _load(args.dev_jsonl)
    selected = [
        (index, row) for index, row in enumerate(rows)
        if index % args.shard_count == args.shard_index
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"groups_shard_{args.shard_index}.jsonl"
    temporary = output_path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for index, row in selected:
            sample_seed = _seed(args.seed, row["sample_id"])
            random.seed(sample_seed)
            torch.manual_seed(sample_seed)
            torch.cuda.manual_seed_all(sample_seed)
            lock = asyncio.Lock()
            actors = []
            for _ in range(args.rollout_n):
                actor = TransformersSegmentActor(
                    model=_Holder(model), processor=processor, device=device,
                    do_sample=True, temperature=1.0, top_p=0.95,
                )
                actor._lock = lock
                actors.append(actor)
            group = asyncio.run(execute_group(
                row, actors, max_new_tokens=args.max_tokens
            ))
            payload = {
                "row_index": index,
                "sample_id": row["sample_id"],
                "seed": sample_seed,
                "rollouts": [result.audit_dict() for result in group],
                "mean_reward": sum(result.scalar_reward for result in group) / len(group),
                "full_reward_rate": sum(result.full_reward for result in group) / len(group),
                "category_supervision_mask": row["category_supervision_mask"],
                "target_slots": row["target_slots"],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()
    temporary.replace(output_path)
    (args.output_dir / f"_SHARD_SUCCESS_{args.shard_index}").write_text(
        f"rows={len(selected)}\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
