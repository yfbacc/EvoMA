"""Fixed-slot, two-layer credit contracts for the EvoMA Qwen3-VL-8B writer."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from training.shared.identifiers import WRITER_CONTRACT as TRAINING_CONTRACT_VERSION
from training.shared.identifiers import WRITER_REWARD as REWARD_VERSION

PROMPT_BATCH_SIZE = 16
ROLLOUT_N = 8
ROLLOUT_STEPS = 60
WORLD_SIZE = 8
ALLOWED_WORLD_SIZES = (4, 8)
TRAIN_ROWS = 196
POLICY_UPDATE_EPOCHS = 2
LEARNING_RATE = 2e-5
ALLOWED_LEARNING_RATES = (LEARNING_RATE,)
KL_COEFFICIENT = 0.01
REQUIRED_UPDATE_PRESERVATION_BONUS = 0.1
MATERIAL_PRESERVATION_OBJECTIVE_MASS = 0.3
DYNAMIC_CANDIDATE_GROUPS_PER_RANK = 16
DYNAMIC_CANDIDATE_GROUPS_TOTAL = 128
SAVE_FREQUENCY = 1
PERMANENT_CHECKPOINT_STEPS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
JUDGED_CATEGORIES = ("character", "environment", "noteworthy")
MUTATION_CATEGORY_WEIGHTS = {
    "character": 1.0,
    "environment": 2.0,
    "noteworthy": 1.5,
}
PRESERVATION_CATEGORY_WEIGHTS = {
    "character": 2.0,
    "environment": 1.0,
    "noteworthy": 1.5,
}
LAYERS = ("gate", "payload")


MATERIAL_ACTIONS = frozenset({"ADD", "UPDATE", "DELETE"})
LEGAL_MEMORY_TYPES = frozenset({"character", "environment", "noteworthy", "style"})
DESCRIPTION_KEYS = frozenset({
    "proposed_text", "description", "state_description",
    "visual_description", "new_description",
})


@dataclass(frozen=True)
class PolicyLimits:
    max_actions_per_shot: int = 8
    max_memory_entries: int = 24
    max_description_tokens: int = 256

    def __post_init__(self) -> None:
        if min(asdict(self).values()) <= 0:
            raise ValueError("all policy limits must be positive")


@dataclass(frozen=True)
class ConstraintReport:
    valid: bool
    reasons: tuple[str, ...]
    material_action_count: int
    memory_entry_count: int
    max_observed_description_tokens: int
    apply_failure_count: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def bank_fingerprint(bank: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(
        _jsonable(bank), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()


def memory_entry_count(bank: Mapping[str, Any]) -> int:
    return sum(
        1
        for section in bank.values() if isinstance(section, Mapping)
        for entry in section.get("entries") or []
        if isinstance(entry, Mapping) and str(entry.get("status", "active")) == "active"
    )


def _description_texts(value: Any) -> list[str]:
    texts: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) in DESCRIPTION_KEYS and isinstance(item, str) and item.strip():
                texts.append(item.strip())
            else:
                texts.extend(_description_texts(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            texts.extend(_description_texts(item))
    return texts


def _entries(bank: Mapping[str, Any], memory_type: str) -> list[Mapping[str, Any]]:
    section = bank.get(memory_type) or {}
    raw = section.get("entries") if isinstance(section, Mapping) else []
    return [entry for entry in raw or [] if isinstance(entry, Mapping)]


def normalize_state_description(value: Any) -> str:
    """Normalize only superficial text variation for exact-state comparison.

    This deliberately is not a semantic-similarity heuristic.  A one-token
    material change such as ``blue`` -> ``amber`` must remain distinguishable.
    Unicode compatibility, case, punctuation, and whitespace are ignored.
    """

    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def duplicate_state_description_provenance(
    *, before_bank: Mapping[str, Any],
    executed_actions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Find executed UPDATEs that append an already-existing logical state.

    Comparison is scoped to the UPDATE target entity and covers every state in
    its pre-shot bank, not only the selected base state.  ADD is not compared
    across different entities because identical appearance text does not imply
    identical identity.
    """

    matches: list[dict[str, Any]] = []
    for action_index, item in enumerate(executed_actions):
        action = item.get("final_action") or {}
        if str(action.get("action_type") or "").upper() != "UPDATE":
            continue
        category = str(action.get("memory_type") or "").lower()
        if category not in JUDGED_CATEGORIES:
            continue
        target_id = str(action.get("target_id") or "")
        candidate_text = str(action.get("proposed_text") or "").strip()
        candidate_normalized = normalize_state_description(candidate_text)
        if not target_id or not candidate_normalized:
            continue
        target = next(
            (
                entry
                for entry in _entries(before_bank, category)
                if str(entry.get("entry_id") or "") == target_id
            ),
            None,
        )
        if target is None:
            continue
        for state in target.get("states") or []:
            if not isinstance(state, Mapping):
                continue
            existing_text = str(state.get("state_description") or "").strip()
            if (
                normalize_state_description(existing_text)
                != candidate_normalized
            ):
                continue
            matches.append(
                {
                    "action_index": action_index,
                    "category": category,
                    "target_id": target_id,
                    "candidate_state_description": candidate_text,
                    "matched_state_idx": int(state.get("state_idx") or 0),
                    "matched_state_description": existing_text,
                }
            )
            break
    return {
        "matches": matches,
        "category_mask": {
            category: int(any(item["category"] == category for item in matches))
            for category in JUDGED_CATEGORIES
        },
    }


def _entry_ids(bank: Mapping[str, Any], memory_type: str) -> set[str]:
    return {str(entry.get("entry_id")) for entry in _entries(bank, memory_type)}


def _state_indices(bank: Mapping[str, Any], memory_type: str, target_id: str) -> set[int]:
    entry = next((
        item for item in _entries(bank, memory_type)
        if str(item.get("entry_id")) == target_id
    ), None)
    if entry is None:
        return set()
    out: set[int] = set()
    for state in entry.get("states") or []:
        try:
            out.add(int(state["state_idx"]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def evaluate_policy_constraints(
    *, before_bank: Mapping[str, Any], final_bank: Mapping[str, Any],
    policy_outputs: Sequence[Any],
    executed_actions: Sequence[Mapping[str, Any]],
    apply_failures: Sequence[Mapping[str, Any]], limits: PolicyLimits,
    token_count: Callable[[str], int],
) -> ConstraintReport:
    reasons: list[str] = []
    actions = [
        dict(item.get("final_action") or {})
        for item in executed_actions
        if str((item.get("final_action") or {}).get("action_type") or "").upper()
        in MATERIAL_ACTIONS
    ]
    if len(actions) > limits.max_actions_per_shot:
        reasons.append(f"max_actions_per_shot:{len(actions)}>{limits.max_actions_per_shot}")
    entry_count = memory_entry_count(final_bank)
    if entry_count > limits.max_memory_entries:
        reasons.append(f"max_memory_entries:{entry_count}>{limits.max_memory_entries}")
    lengths = [max(0, int(token_count(text))) for text in [
        *_description_texts(policy_outputs), *_description_texts(executed_actions)
    ]]
    maximum = max(lengths, default=0)
    if maximum > limits.max_description_tokens:
        reasons.append(f"max_description_tokens:{maximum}>{limits.max_description_tokens}")
    if apply_failures:
        reasons.append(f"apply_failures:{len(apply_failures)}")
    non_object_records = sum(
        not isinstance(record, Mapping) for record in policy_outputs
    )
    if non_object_records:
        reasons.append(f"direct_policy_non_object_record:{non_object_records}")
    if any(
        bool(record.get("invalid"))
        for record in policy_outputs if isinstance(record, Mapping)
    ):
        reasons.append("direct_policy_invalid_record")
    for index, action in enumerate(actions):
        action_type = str(action.get("action_type") or "").upper()
        memory_type = str(action.get("memory_type") or "").lower()
        if memory_type not in LEGAL_MEMORY_TYPES:
            reasons.append(f"action[{index}].illegal_memory_type:{memory_type}")
            continue
        if action_type in {"UPDATE", "DELETE"}:
            target_id = str(action.get("target_id") or "")
            if target_id not in _entry_ids(before_bank, memory_type):
                reasons.append(f"action[{index}].illegal_target_id:{target_id}")
                continue
            if action_type == "UPDATE" and memory_type != "style":
                raw = action.get("target_state_idx")
                try:
                    state_idx = int(raw)
                except (TypeError, ValueError):
                    reasons.append(f"action[{index}].illegal_state_idx:{raw}")
                else:
                    valid = _state_indices(before_bank, memory_type, target_id)
                    if valid and state_idx not in valid:
                        reasons.append(f"action[{index}].illegal_state_idx:{state_idx}")
    unique = tuple(dict.fromkeys(reasons))
    return ConstraintReport(
        valid=not unique, reasons=unique, material_action_count=len(actions),
        memory_entry_count=entry_count,
        max_observed_description_tokens=maximum,
        apply_failure_count=len(apply_failures),
    )


def is_shareable_no_action(
    *, before_bank: Mapping[str, Any], final_bank: Mapping[str, Any],
    executed_actions: Sequence[Mapping[str, Any]],
    apply_failures: Sequence[Mapping[str, Any]],
) -> bool:
    material = [
        item for item in executed_actions
        if str((item.get("final_action") or {}).get("action_type") or "").upper()
        in MATERIAL_ACTIONS
    ]
    return (
        not material and not apply_failures
        and bank_fingerprint(before_bank) == bank_fingerprint(final_bank)
    )


def scalar_group_advantages(rewards: Any, valid_mask: Any, *, epsilon: float = 1e-6):
    """Normalize one prompt's scalar rewards; skip zero-variance groups."""

    import torch

    if rewards.ndim != 1 or valid_mask.shape != rewards.shape:
        raise ValueError("rewards and valid_mask must be same-shape vectors")
    advantages = torch.zeros_like(rewards)
    trainable = torch.zeros_like(valid_mask, dtype=torch.bool)
    selected = rewards[valid_mask]
    if selected.numel() < 2:
        return advantages, trainable, "insufficient"
    std = selected.std(unbiased=False)
    if float(std.item()) <= 0.0:
        return advantages, trainable, "zero_variance"
    advantages[valid_mask] = (selected - selected.mean()) / (std + epsilon)
    trainable[valid_mask] = True
    return advantages, trainable, "signal"


def fixed_slot_layer_rewards(
    *,
    teacher_mask: Mapping[str, Any],
    decisions: Mapping[str, Any],
    category_quality_rewards: Mapping[str, Any],
    category_quality_valid_masks: Mapping[str, Any],
    fully_action_linked_mask: Mapping[str, Any],
    execution_complete_mask: Mapping[str, Any],
    contract_valid: bool,
    supervision_mask: Mapping[str, Any] | None = None,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
]:
    """Build independent gate and payload supervision for each fixed slot.

    Gate credit asks only whether the explicit WRITE/KEEP decision agrees with
    Gemini lineage. Payload credit exists only for WRITE. A preservation WRITE
    is immediately wrong; a required WRITE inherits the strict action
    quality result and additionally requires *every* created category state to
    be selected by retriever. Infrastructure-missing Judge outcomes stay masked.
    """

    supervision = (
        {category: 1 for category in JUDGED_CATEGORIES}
        if supervision_mask is None else supervision_mask
    )
    fields = (
        teacher_mask,
        decisions,
        category_quality_rewards,
        category_quality_valid_masks,
        fully_action_linked_mask,
        execution_complete_mask,
        supervision,
    )
    if any(set(field) != set(JUDGED_CATEGORIES) for field in fields):
        raise ValueError("all fixed-slot mappings must contain exactly three categories")
    rewards: dict[str, dict[str, float]] = {}
    valid: dict[str, dict[str, float]] = {}
    for category in JUDGED_CATEGORIES:
        required = int(teacher_mask[category])
        if required not in {0, 1}:
            raise ValueError("teacher mask values must be binary")
        decision = str(decisions[category]).upper()
        if decision not in {"KEEP", "WRITE"}:
            raise ValueError(f"invalid fixed-slot decision {category}={decision!r}")
        supervised = int(supervision[category])
        if supervised not in {0, 1}:
            raise ValueError("slot supervision mask must be binary")
        expected = "WRITE" if required else "KEEP"
        rewards[category] = {
            "gate": 1.0 if decision == expected else -1.0,
            "payload": 0.0,
        }
        valid[category] = {
            "gate": float(bool(contract_valid) and bool(supervised)),
            "payload": 0.0,
        }
        if not contract_valid or not supervised or decision != "WRITE":
            continue
        valid[category]["payload"] = (
            1.0 if not required else float(category_quality_valid_masks[category])
        )
        if not required:
            rewards[category]["payload"] = -1.0
            continue
        quality = float(category_quality_rewards[category])
        linked = int(fully_action_linked_mask[category])
        execution_complete = int(execution_complete_mask[category])
        if quality not in {-1.0, 1.0} and valid[category]["payload"]:
            raise ValueError("available category quality reward must be -1 or +1")
        if linked not in {0, 1}:
            raise ValueError("fully-action-linked mask must be binary")
        if execution_complete not in {0, 1}:
            raise ValueError("execution-complete mask must be binary")
        rewards[category]["payload"] = (
            1.0 if quality == 1.0 and linked and execution_complete else -1.0
        )
    return rewards, valid


def positive_payload_judge_plan(
    *,
    teacher_mask: Mapping[str, Any],
    supervision_mask: Mapping[str, Any],
    decisions: Mapping[str, Any],
    executed_mask: Mapping[str, Any],
    duplicate_description_mask: Mapping[str, Any],
    fully_action_linked_mask: Mapping[str, Any],
    execution_complete_mask: Mapping[str, Any],
    contract_valid: bool,
) -> dict[str, Any]:
    """Select only categories whose payload can still receive ``+1``.

    This is a deterministic, side-effect-free mirror of the hard gates in
    :func:`fixed_slot_layer_rewards`.  A skipped Judge result cannot change a
    trainable payload reward: every skipped category is either unsupervised,
    has no payload, or is already forced to ``-1`` by an earlier gate.
    """

    fields = (
        teacher_mask,
        supervision_mask,
        decisions,
        executed_mask,
        duplicate_description_mask,
        fully_action_linked_mask,
        execution_complete_mask,
    )
    if any(set(field) != set(JUDGED_CATEGORIES) for field in fields):
        raise ValueError("all lazy-Judge mappings must contain exactly three categories")

    eligible: list[str] = []
    skipped: dict[str, str] = {}
    for category in JUDGED_CATEGORIES:
        required = int(teacher_mask[category])
        supervised = int(supervision_mask[category])
        executed = int(executed_mask[category])
        duplicate = int(duplicate_description_mask[category])
        fully_linked = int(fully_action_linked_mask[category])
        execution_complete = int(execution_complete_mask[category])
        decision = str(decisions[category]).upper()
        if any(value not in {0, 1} for value in (
            required,
            supervised,
            executed,
            duplicate,
            fully_linked,
            execution_complete,
        )):
            raise ValueError("lazy-Judge masks must be binary")
        if decision not in {"KEEP", "WRITE"}:
            raise ValueError(f"invalid fixed-slot decision {category}={decision!r}")
        if fully_linked and not executed:
            raise ValueError("fully linked payload requires an executed mutation")
        if duplicate and not executed:
            raise ValueError("duplicate payload requires an executed mutation")

        reason = ""
        if not supervised:
            reason = "category_not_supervised"
        elif not required:
            reason = "teacher_requires_preservation"
        elif not contract_valid:
            reason = "policy_payload_credit_invalid"
        elif decision != "WRITE":
            reason = "slot_decision_keep"
        elif not executed:
            reason = "no_executed_mutation"
        elif duplicate:
            reason = "duplicate_state_description"
        elif not execution_complete:
            reason = "category_execution_incomplete"
        elif not fully_linked:
            reason = "created_state_not_fully_selected"
        else:
            eligible.append(category)
        if reason:
            skipped[category] = reason

    if set(eligible).intersection(skipped):
        raise RuntimeError("lazy-Judge category cannot be both eligible and skipped")
    if set(eligible).union(skipped) != set(JUDGED_CATEGORIES):
        raise RuntimeError("lazy-Judge plan must classify every category")
    return {
        "mode": "positive_payload_only",
        "eligible_categories": eligible,
        "skipped_categories": skipped,
    }


def category_objective_masses(
    teacher_mask: Mapping[str, Any],
    supervision_mask: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Return fixed per-prompt category mass without batch difficulty weighting."""

    if set(teacher_mask) != set(JUDGED_CATEGORIES):
        raise ValueError("teacher mask must contain exactly three categories")
    supervision = (
        {category: 1 for category in JUDGED_CATEGORIES}
        if supervision_mask is None else supervision_mask
    )
    if set(supervision) != set(JUDGED_CATEGORIES):
        raise ValueError("supervision mask must contain exactly three categories")
    if any(int(supervision[category]) not in {0, 1} for category in JUDGED_CATEGORIES):
        raise ValueError("supervision mask values must be binary")
    required = [
        category for category in JUDGED_CATEGORIES
        if int(supervision[category]) and int(teacher_mask[category])
    ]
    preservation = [
        category for category in JUDGED_CATEGORIES
        if int(supervision[category]) and not int(teacher_mask[category])
    ]
    if any(int(teacher_mask[category]) not in {0, 1} for category in JUDGED_CATEGORIES):
        raise ValueError("teacher mask values must be binary")
    masses = {category: 0.0 for category in JUDGED_CATEGORIES}

    def assign(categories: Sequence[str], weights: Mapping[str, float], total: float) -> None:
        denominator = sum(float(weights[category]) for category in categories)
        if categories and denominator <= 0.0:
            raise ValueError("category weights must be positive")
        for category in categories:
            masses[category] = total * float(weights[category]) / denominator

    if required:
        assign(required, MUTATION_CATEGORY_WEIGHTS, 1.0)
        assign(
            preservation,
            PRESERVATION_CATEGORY_WEIGHTS,
            MATERIAL_PRESERVATION_OBJECTIVE_MASS,
        )
    else:
        assign(preservation, PRESERVATION_CATEGORY_WEIGHTS, 1.0)
    return masses


def two_layer_group_advantages(
    reward_rows: Sequence[Mapping[str, Mapping[str, Any]]],
    valid_rows: Sequence[Mapping[str, Mapping[str, Any]]],
    *,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Normalize each prompt/category/layer unit independently.

    Only mixed success/failure units contain comparative GRPO signal and use
    standard N-way normalization.  All-success and all-failure units are both
    skipped: assigning the same negative advantage to an all-failure group
    cannot identify a better sampled action and violates group centering.
    """

    import torch

    if not reward_rows or len(reward_rows) != len(valid_rows):
        raise ValueError("reward and validity rows must be non-empty and aligned")
    count = len(reward_rows)
    advantages: dict[str, dict[str, Any]] = {
        category: {} for category in JUDGED_CATEGORIES
    }
    trainable: dict[str, dict[str, Any]] = {
        category: {} for category in JUDGED_CATEGORIES
    }
    statuses: dict[str, dict[str, str]] = {
        category: {} for category in JUDGED_CATEGORIES
    }
    accepted = False
    for category in JUDGED_CATEGORIES:
        for layer in LAYERS:
            values = torch.tensor(
                [float(row[category][layer]) for row in reward_rows],
                dtype=torch.float32,
            )
            valid = torch.tensor(
                [bool(row[category][layer]) for row in valid_rows],
                dtype=torch.bool,
            )
            unit_advantage = torch.zeros(count, dtype=torch.float32)
            unit_trainable = torch.zeros(count, dtype=torch.bool)
            selected = values[valid]
            if selected.numel() < 2:
                status = "insufficient"
            elif bool((selected == 1.0).all()):
                status = "all_success"
            elif bool((selected == -1.0).all()):
                status = "all_failure_skip"
            else:
                std = selected.std(unbiased=False)
                if float(std.item()) <= 0.0:
                    status = "zero_variance"
                else:
                    status = "signal"
                    unit_advantage[valid] = (
                        selected - selected.mean()
                    ) / (std + float(epsilon))
                    unit_trainable[valid] = True
                    accepted = True
            advantages[category][layer] = unit_advantage
            trainable[category][layer] = unit_trainable
            statuses[category][layer] = status
    return {
        "accepted": accepted,
        "status": "vector_signal" if accepted else "no_vector_signal",
        "advantages": advantages,
        "trainable": trainable,
        "unit_status": statuses,
    }


def teacher_update_mask(
    sample_kind: str, lineage_active_mask: Mapping[str, Any]
) -> dict[str, int]:
    """Map linked-category lineage into update-vs-preservation supervision."""

    if set(lineage_active_mask) != set(JUDGED_CATEGORIES):
        raise ValueError("lineage category mask must contain exactly three categories")
    mask = {
        category: int(lineage_active_mask[category])
        for category in JUDGED_CATEGORIES
    }
    if any(value not in {0, 1} for value in mask.values()):
        raise ValueError("lineage category mask values must be binary")
    if sample_kind == "material_transition":
        if not any(mask.values()):
            raise ValueError("material transition must update at least one category")
        return mask
    if sample_kind == "preservation_control":
        return {category: 0 for category in JUDGED_CATEGORIES}
    raise ValueError(f"invalid sample kind {sample_kind!r}")


def direct_write_mutation_mask(writes: Any) -> dict[str, int]:
    """Find raw writer direct writes before Controller validation."""

    mask = {category: 0 for category in JUDGED_CATEGORIES}
    if not isinstance(writes, Sequence) or isinstance(writes, (str, bytes)):
        return mask
    for write in writes:
        if not isinstance(write, Mapping):
            continue
        operation = str(write.get("op") or "").lower()
        category = str(write.get("type") or "").lower()
        if operation in {"add", "update", "delete"} and category in mask:
            mask[category] = 1
    return mask


def executed_mutation_mask(
    executed_actions: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Find category writes accepted by the Controller and successfully applied."""

    mask = {category: 0 for category in JUDGED_CATEGORIES}
    for item in executed_actions:
        action = item.get("final_action") or {}
        action_type = str(action.get("action_type") or "").upper()
        category = str(action.get("memory_type") or "").lower()
        if action_type in MATERIAL_ACTIONS and category in mask:
            mask[category] = 1
    return mask


def action_linked_reference_provenance(
    *,
    created_state_refs: Iterable[tuple[str, int, int]],
    selected_state_refs: Iterable[tuple[str, int, int]],
) -> dict[str, Any]:
    """Link an executed ADD/UPDATE to the exact state selected by retriever.

    A category-level mutation is not enough: its newly created logical state
    must occur in the final, validated retriever reference selections.  Matching
    the full ``(category, entity idx, state idx)`` tuple prevents a mutation on
    entity A from receiving credit because an old state of entity B happened
    to satisfy the final-reference Judge.
    """

    def normalize(
        values: Iterable[tuple[str, int, int]], label: str
    ) -> set[tuple[str, int, int]]:
        normalized: set[tuple[str, int, int]] = set()
        for position, value in enumerate(values):
            if not isinstance(value, (tuple, list)) or len(value) != 3:
                raise ValueError(f"{label}[{position}] must be a three-field state ref")
            category = str(value[0]).lower()
            if category not in JUDGED_CATEGORIES:
                raise ValueError(f"{label}[{position}] has invalid category {category!r}")
            try:
                idx = int(value[1])
                state_idx = int(value[2])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{label}[{position}] requires integer idx/state_idx"
                ) from exc
            normalized.add((category, idx, state_idx))
        return normalized

    created = normalize(created_state_refs, "created_state_refs")
    selected = normalize(selected_state_refs, "selected_state_refs")
    linked = created.intersection(selected)
    order = {category: index for index, category in enumerate(JUDGED_CATEGORIES)}
    sort_key = lambda item: (order[item[0]], item[1], item[2])
    return {
        "created_state_refs": sorted(created, key=sort_key),
        "selected_state_refs": sorted(selected, key=sort_key),
        "linked_state_refs": sorted(linked, key=sort_key),
        "category_mask": {
            category: int(any(ref[0] == category for ref in linked))
            for category in JUDGED_CATEGORIES
        },
        "created_count": {
            category: sum(ref[0] == category for ref in created)
            for category in JUDGED_CATEGORIES
        },
        "linked_count": {
            category: sum(ref[0] == category for ref in linked)
            for category in JUDGED_CATEGORIES
        },
        "fully_linked_category_mask": {
            category: int(
                any(ref[0] == category for ref in created)
                and all(ref in linked for ref in created if ref[0] == category)
            )
            for category in JUDGED_CATEGORIES
        },
    }


def tiered_category_rewards(
    *, teacher_mask: Mapping[str, Any], judge_rewards: Mapping[str, Any],
    executed_mask: Mapping[str, Any], action_linked_mask: Mapping[str, Any],
    duplicate_description_mask: Mapping[str, Any],
    policy_valid: bool, update_judge_available: bool,
) -> tuple[dict[str, float], dict[str, float]]:
    """Map every available category outcome to the strict signed reward.

    Required update receives +1 only when a mutation was executed, the exact
    state created by that action is not a normalized-exact duplicate of any
    pre-shot state on the same entity, is selected by final retriever, and the
    semantic judge says YES. Preservation depends only on executed mutation, as
    before. Invalid policy output still receives -1 everywhere, and unavailable
    Judge outcomes remain masked rather than turning infrastructure failure
    into policy supervision.
    """

    fields = (
        teacher_mask,
        judge_rewards,
        executed_mask,
        action_linked_mask,
        duplicate_description_mask,
    )
    if any(set(field) != set(JUDGED_CATEGORIES) for field in fields):
        raise ValueError("all mappings must contain exactly three categories")
    rewards: dict[str, float] = {}
    valid_masks: dict[str, float] = {}
    for category in JUDGED_CATEGORIES:
        update = int(teacher_mask[category])
        executed = int(executed_mask[category])
        action_linked = int(action_linked_mask[category])
        duplicate = int(duplicate_description_mask[category])
        judge = float(judge_rewards[category])
        if any(value not in {0, 1} for value in (
            update, executed, action_linked, duplicate
        )):
            raise ValueError("category masks must be binary")
        if action_linked and not executed:
            raise ValueError("action-linked state requires an executed category mutation")
        if duplicate and not executed:
            raise ValueError("duplicate state description requires an executed mutation")
        if judge not in {0.0, 1.0}:
            raise ValueError("Category judge rewards must be binary")
        if not policy_valid:
            rewards[category] = -1.0
            valid_masks[category] = 1.0
        elif update:
            if not executed:
                rewards[category] = -1.0
                valid_masks[category] = 1.0
            elif duplicate:
                rewards[category] = -1.0
                valid_masks[category] = 1.0
            elif not action_linked:
                rewards[category] = -1.0
                valid_masks[category] = 1.0
            elif update_judge_available:
                rewards[category] = 1.0 if judge == 1.0 else -1.0
                valid_masks[category] = 1.0
            else:
                rewards[category] = 0.0
                valid_masks[category] = 0.0
        else:
            rewards[category] = 1.0 if not executed else -1.0
            valid_masks[category] = 1.0
    return rewards, valid_masks


def balanced_scalar_reward(
    category_rewards: Mapping[str, Any], teacher_mask: Mapping[str, Any],
    category_valid_masks: Mapping[str, Any],
) -> tuple[float, float]:
    """Return the required-update-primary scalar used by the writer.

    Required categories are the primary objective.  Preservation contributes
    only after every required category succeeds, so it can never rank NOOP
    above another rollout merely because both failed the requested update.
    Pure preservation-control prompts continue to use preservation alone.
    """

    components = required_update_primary_components(
        category_rewards, teacher_mask, category_valid_masks
    )
    return float(components["reward"]), float(components["valid"])


def required_update_primary_components(
    category_rewards: Mapping[str, Any], teacher_mask: Mapping[str, Any],
    category_valid_masks: Mapping[str, Any],
) -> dict[str, float | bool | None]:
    """Expose the primary and secondary scores for reward/audit/sampling.

    Signed category rewards remain the authoritative gate.  They are mapped
    to binary successes before taking weighted fractions.  For material
    prompts, ``Q < 1`` yields exactly ``Q``; only ``Q == 1`` receives the small
    preservation refinement bonus.  This makes the ordering lexicographic
    without an AND-sparse primary score when several categories are required.
    """

    fields = (category_rewards, teacher_mask, category_valid_masks)
    if any(set(field) != set(JUDGED_CATEGORIES) for field in fields):
        raise ValueError("all mappings must contain exactly three categories")
    if not all(bool(category_valid_masks[category]) for category in JUDGED_CATEGORIES):
        return {
            "reward": 0.0,
            "valid": 0.0,
            "required_update_score": None,
            "preservation_score": None,
            "required_update_complete": False,
            "has_required_update": bool(any(int(teacher_mask[c]) for c in JUDGED_CATEGORIES)),
        }
    if any(
        float(category_rewards[category]) not in {-1.0, 1.0}
        for category in JUDGED_CATEGORIES
    ):
        raise ValueError("available strict category rewards must be -1 or +1")
    update = [
        (
            float(float(category_rewards[category]) == 1.0),
            MUTATION_CATEGORY_WEIGHTS[category],
        )
        for category in JUDGED_CATEGORIES if int(teacher_mask[category]) == 1
    ]
    preservation = [
        (
            float(float(category_rewards[category]) == 1.0),
            PRESERVATION_CATEGORY_WEIGHTS[category],
        )
        for category in JUDGED_CATEGORIES if int(teacher_mask[category]) == 0
    ]
    def weighted_mean(terms: Sequence[tuple[float, float]]) -> float:
        denominator = sum(weight for _, weight in terms)
        if denominator <= 0.0:
            raise ValueError("category reward weights must be positive")
        return sum(value * weight for value, weight in terms) / denominator

    update_score = weighted_mean(update) if update else None
    preservation_score = weighted_mean(preservation) if preservation else None
    update_complete = bool(update) and all(value == 1.0 for value, _ in update)
    if update:
        reward = float(update_score)
        if update_complete and preservation_score is not None:
            reward += REQUIRED_UPDATE_PRESERVATION_BONUS * preservation_score
    elif preservation_score is not None:
        reward = preservation_score
    else:  # The fixed three-category contract makes this unreachable.
        raise ValueError("at least one reward category is required")
    return {
        "reward": float(reward),
        "valid": 1.0,
        "required_update_score": update_score,
        "preservation_score": preservation_score,
        "required_update_complete": update_complete,
        "has_required_update": bool(update),
    }


def dapo_group_status(
    category_reward_rows: Sequence[Mapping[str, Any]],
    teacher_mask: Mapping[str, Any],
    category_valid_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify one N-way prompt group for DAPO dynamic sampling.

    The diagnostic scalar deliberately has no preservation variation while required
    updates are incomplete.  Consequently scalar variance is safe to use here:
    it can arise from required-update progress, or from preservation refinement
    only after all required updates succeed.  Infrastructure-incomplete groups
    are rejected rather than normalized over a smaller, changing group.
    """

    if not category_reward_rows or len(category_reward_rows) != len(category_valid_rows):
        raise ValueError("reward and validity rows must be non-empty and aligned")
    components = [
        required_update_primary_components(rewards, teacher_mask, masks)
        for rewards, masks in zip(category_reward_rows, category_valid_rows)
    ]
    if not all(bool(item["valid"]) for item in components):
        return {
            "accepted": False,
            "status": "infrastructure_incomplete",
            "rewards": [float(item["reward"]) for item in components],
            "primary_scores": [item["required_update_score"] for item in components],
        }
    rewards = [float(item["reward"]) for item in components]
    primary = [item["required_update_score"] for item in components]
    if max(rewards) > min(rewards):
        status = (
            "primary_signal"
            if len({value for value in primary if value is not None}) > 1
            else "preservation_refinement_signal"
        )
        return {
            "accepted": True,
            "status": status,
            "rewards": rewards,
            "primary_scores": primary,
        }
    if bool(components[0]["has_required_update"]):
        if all(value == 1.0 for value in primary):
            status = "all_required_pass"
        elif all(value == 0.0 for value in primary):
            status = "all_required_fail"
        else:
            status = "required_zero_variance"
    else:
        status = "all_preservation_pass" if rewards[0] == 1.0 else "preservation_zero_variance"
    return {
        "accepted": False,
        "status": status,
        "rewards": rewards,
        "primary_scores": primary,
    }


def linked_category_reward(
    category_rewards: Mapping[str, float], active_mask: Mapping[str, Any]
) -> float:
    if set(active_mask) != set(JUDGED_CATEGORIES):
        raise ValueError("active category mask must contain exactly three judged categories")
    weights = {category: int(active_mask[category]) for category in JUDGED_CATEGORIES}
    if any(value not in {0, 1} for value in weights.values()):
        raise ValueError("active category mask values must be binary")
    active_categories = [
        category for category in JUDGED_CATEGORIES if weights[category]
    ]
    if not active_categories:
        raise ValueError("at least one reward category must be active")
    return float(all(
        float(category_rewards[category]) == 1.0
        for category in active_categories
    ))
