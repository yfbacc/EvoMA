"""Training artifact identifiers and exact aliases from the paper runs."""

from collections.abc import Mapping
from typing import Any

from utils.role_names import role_fields

WRITER_VARIANT = "evoma_writer_policy"
RETRIEVER_VARIANT = "evoma_retriever_policy"
WRITER_CONTRACT = "evoma_writer_grpo_8b_60step"
RETRIEVER_CONTRACT = "evoma_retriever_grpo_8b_25step"
WRITER_REWARD = "writer_action_linked_semantic_continuity"
RETRIEVER_REWARD = "retriever_exact_entity_state_selection"
JUDGE_PROTOCOL = "teacher_reference_semantic_continuity"
DEV_CONTRACT = "writer_fixed_slots_fixed_seed_n8"
DEV_REWARD = "Category gate and payload rewards with a diagnostic scalar"
UNIQUE_OVERFLOW_RULE = "fixed_prefix_then_unique_overflow"
OVERFLOW_RULE = "fixed_prefix_then_unique_overflow_before_repeated_sampling"

# The 8B paper run extended its original 40-step schedule to 60 steps.
# The 4B continuation checkpoint is a different policy and has no alias.
PAPER_WRITER_CONTRACT = (
    "writer_memory_r1_fixed_slots_qwen3vl8b_v27_v24data_b16n8_40step_"
    "canonicalized_first_completion_two_layer_vector_dapo_lazy_text_judge_v6"
)
_TRAINING_CONTRACTS = {
    PAPER_WRITER_CONTRACT: WRITER_CONTRACT,
    "retriever_answer_r1_fixed_slots_qwen3vl8b_v27_b16n8_25step_"
    "frozen_writerv27_step50_aliasfree_exact_idx_state_vector_grpo": RETRIEVER_CONTRACT,
}
_JUDGE_PROTOCOLS = {
    "gemini_teacher_reference_text_semantic_set_v6_continuity_20260903": JUDGE_PROTOCOL,
}

_ALIASES = {
    "training_contract_version": _TRAINING_CONTRACTS,
    "parent_training_contract_version": _TRAINING_CONTRACTS,
    "judge_protocol": _JUDGE_PROTOCOLS,
    "protocol_version": _JUDGE_PROTOCOLS,
    "variant": {
        "writer_memory_r1_trainable_slim_direct_fixed_slots_qwen3vl4b_v24": WRITER_VARIANT,
        "writer_memory_r1_trainable_slim_direct_v15": WRITER_VARIANT,
        "retriever_answer_r1_trainable_slim_direct_fixed_slots_qwen3vl8b_v27": RETRIEVER_VARIANT,
    },
    "reward_version": {
        "gemini_teacher_reference_text_v6_action_linked_normalized_exact_duplicate_fixed_slot_gate_payload_lazy_judge_v27": WRITER_REWARD,
        "teacher_validated_plan_exact_idx_semantic_mapped_state_fixed_slot_gate_payload_v27": RETRIEVER_REWARD,
    },
    "evaluation_contract": {"v21_fixed_slots_canonicalized_two_layer_dev_v5_fixed_seed_n8_v1": DEV_CONTRACT},
    "reward": {"v21 gate/payload layer rewards plus v19-comparable diagnostic scalar": DEV_REWARD},
    "dynamic_candidate_overflow": {
        "first 128 preserve the frozen v21 schedule; deterministic unique "
        "overflow is consulted only until B16 mixed groups are filled": UNIQUE_OVERFLOW_RULE,
        "first 128 preserve the frozen v24 schedule; deterministic unique "
        "overflow is consulted only until B16 mixed groups are filled": UNIQUE_OVERFLOW_RULE,
        "first 128 preserve the frozen v24 schedule; deterministic overflow is "
        "consulted only until B16 mixed groups are filled; all unique prompts are "
        "exhausted before any prompt is repeated with fresh stochastic rollouts": OVERFLOW_RULE,
    },
}


def training_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize identifiers at read time, leaving messages and sample IDs intact."""
    result = role_fields(record)
    for field, aliases in _ALIASES.items():
        value = result.get(field)
        if isinstance(value, str):
            result[field] = aliases.get(value, value)
    return result
