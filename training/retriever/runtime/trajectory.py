"""One-pass retriever rollout against a precompiled fixed student bank."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from training.shared.segments import PolicySegment
from training.shared.actor import TransformersSegmentActor

from ..contracts import CATEGORIES, ParsedRetriever, fixed_slot_rewards, parse_fixed_slots
from ..credit import JsonSpanError, RetrieverTokenCredit, build_retriever_token_credit


@dataclass
class RetrieverTrajectory:
    rollout_index: int
    sample_id: str
    segment: PolicySegment
    response_text: str
    parsed: ParsedRetriever
    token_credit: RetrieverTokenCredit | None
    token_credit_error: str
    layer_rewards: dict[str, dict[str, float]]
    layer_valid_masks: dict[str, dict[str, float]]
    target_slots: dict[str, dict[str, Any]]
    category_supervision_mask: dict[str, int]

    @property
    def full_reward(self) -> float:
        valid = [
            self.layer_rewards[category][layer]
            for category in CATEGORIES
            for layer in ("gate", "payload")
            if self.layer_valid_masks[category][layer]
        ]
        return float(bool(valid) and all(value == 1.0 for value in valid))

    @property
    def scalar_reward(self) -> float:
        values = [
            self.layer_rewards[category][layer]
            for category in CATEGORIES
            for layer in ("gate", "payload")
            if self.layer_valid_masks[category][layer]
        ]
        return sum(values) / len(values) if values else 0.0

    def audit_dict(self) -> dict[str, Any]:
        return {
            "rollout": self.rollout_index,
            "sample_id": self.sample_id,
            "response_text": self.response_text,
            "schema_valid": self.parsed.valid,
            "schema_error": self.parsed.error,
            "parsed_slots": self.parsed.slots,
            "target_slots": self.target_slots,
            "category_supervision_mask": self.category_supervision_mask,
            "layer_rewards": self.layer_rewards,
            "layer_valid_masks": self.layer_valid_masks,
            "token_credit_valid": self.token_credit is not None,
            "token_credit_error": self.token_credit_error,
            "scalar_reward": self.scalar_reward,
            "full_reward": self.full_reward,
            "response_tokens": len(self.segment.response_ids),
        }


async def execute_one(
    row: Mapping[str, Any], actor: TransformersSegmentActor, *, rollout_index: int,
    max_new_tokens: int = 512,
) -> RetrieverTrajectory:
    before = len(actor.segments)
    text = await actor.generate(
        copy.deepcopy(list(row["retriever_messages"])),
        stage="retriever",
        max_new_tokens=max_new_tokens,
    )
    if len(actor.segments) != before + 1:
        raise RuntimeError("retriever must produce exactly one attributable completion")
    segment = actor.segments[-1]
    parsed = parse_fixed_slots(text)
    credit: RetrieverTokenCredit | None = None
    error = ""
    if parsed.valid:
        try:
            credit = build_retriever_token_credit(
                text=text,
                response_ids=segment.response_ids,
                tokenizer=actor.processor.tokenizer,
            )
        except JsonSpanError as exc:
            error = str(exc)
    rewards, masks = fixed_slot_rewards(
        parsed,
        target_slots=row["target_slots"],
        supervision_mask=row["category_supervision_mask"],
    )
    # Without exact scalar spans policy credit is unavailable. Keep the raw
    # completion for KL/audit, but do not leak wrapper-token policy gradients.
    if credit is None:
        masks = {
            category: {layer: 0.0 for layer in ("gate", "payload")}
            for category in CATEGORIES
        }
    return RetrieverTrajectory(
        rollout_index=rollout_index,
        sample_id=str(row["sample_id"]),
        segment=segment,
        response_text=text,
        parsed=parsed,
        token_credit=credit,
        token_credit_error=error,
        layer_rewards=rewards,
        layer_valid_masks=masks,
        target_slots=copy.deepcopy(row["target_slots"]),
        category_supervision_mask={
            category: int(row["category_supervision_mask"][category])
            for category in CATEGORIES
        },
    )


async def execute_group(
    row: Mapping[str, Any], actors: Sequence[TransformersSegmentActor], *,
    max_new_tokens: int = 512,
) -> list[RetrieverTrajectory]:
    # Actors share one model and serialize through their common GPU. Keeping N
    # independent actor objects preserves an explicit segment buffer per sample.
    output = []
    for index, actor in enumerate(actors):
        output.append(await execute_one(
            row, actor, rollout_index=index, max_new_tokens=max_new_tokens
        ))
    return output
