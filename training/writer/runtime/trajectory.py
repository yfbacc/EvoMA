"""Direct Qwen3-VL writer -> Controller -> retriever -> semantic judge."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch

from agentic_memory.controller import _loose_json, _normalize_fixed_slot_writer_output
from interfaces.agentic_memory import (
    CharacterMemoryEntry,
    EnvironmentMemoryEntry,
    NoteworthyMemoryEntry,
    StyleMemoryEntry,
)
from interfaces.shot_description import ShotDescription
from training.shared.segments import PolicySegment
from training.shared.segments import _style_text
from training.shared.actor import TransformersSegmentActor
from training.shared.samples import resolved_runtime_sample
from utils.role_names import response_token_limit

from ..contracts import (
    action_linked_reference_provenance,
    balanced_scalar_reward,
    ConstraintReport,
    direct_write_mutation_mask,
    duplicate_state_description_provenance,
    executed_mutation_mask as build_executed_mutation_mask,
    JUDGED_CATEGORIES,
    PolicyLimits,
    positive_payload_judge_plan,
    evaluate_policy_constraints,
    is_shareable_no_action,
    teacher_update_mask,
    tiered_category_rewards,
    fixed_slot_layer_rewards,
)
from ..credit import FixedSlotTokenCredit, JsonSpanError, build_fixed_slot_token_credit
from ..judge.evaluator import TeacherReferenceEvaluator, TeacherReferenceOutcome
from .reference_package import selected_reference_package
from .text_memory import TextOnlyAgenticMemoryManager


class FrozenRawChatModel:
    """Greedy direct retriever/name inference on raw weights with LoRA disabled."""

    def __init__(self, actor: TransformersSegmentActor) -> None:
        self.actor = actor
        self.stage = "auxiliary"

    def set_stage(self, stage: str) -> None:
        if stage not in {"auxiliary", "retriever"}:
            raise ValueError(stage)
        self.stage = stage

    async def ainvoke(self, messages: Sequence[Mapping[str, Any]]) -> SimpleNamespace:
        async with self.actor._lock:
            _, inputs = self.actor._inputs(messages)
            limit = response_token_limit(self.stage, 512 if self.stage == "retriever" else 1024)
            module = self.actor.module
            was_training = module.training
            module.eval()
            try:
                with module.disable_adapter(), torch.inference_mode():
                    generated = module.generate(
                        **inputs, max_new_tokens=limit, do_sample=False, use_cache=True
                    )
            finally:
                if was_training:
                    module.train()
            prompt_length = int(inputs["input_ids"].shape[1])
            text = self.actor.processor.tokenizer.decode(
                generated[0, prompt_length:].tolist(), skip_special_tokens=True
            )
            return SimpleNamespace(content=text)


def _model_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return dict(value.model_dump(mode="json"))
    if hasattr(value, "dict"):
        return dict(value.dict())
    return dict(value)


def _validate_model(model: Any, value: Any) -> Any:
    return (
        model.model_validate(value)
        if hasattr(model, "model_validate")
        else model.parse_obj(value)
    )


def manager_bank(manager: Any) -> dict[str, Any]:
    return {
        kind: {"entries": [_model_dict(item) for item in getattr(manager, attr)]}
        for kind, attr in (
            ("character", "character_memory"),
            ("environment", "environment_memory"),
            ("style", "style_memory"),
            ("noteworthy", "noteworthy_memory"),
        )
    }


def _registry_entries(sample: Mapping[str, Any], memory_type: str) -> list[dict[str, Any]]:
    section = (sample.get("pre_shot_memory_bank") or {}).get(memory_type) or {}
    entries = section.get("entries") if isinstance(section, Mapping) else []
    return [copy.deepcopy(dict(entry)) for entry in entries or [] if isinstance(entry, Mapping)]


def build_manager(
    sample: Mapping[str, Any], raw_model: Any, working_dir: Path
) -> TextOnlyAgenticMemoryManager:
    manager = TextOnlyAgenticMemoryManager(
        chat_model=raw_model,
        stage_action_chat_model=raw_model,
        image_generator=None,
        character_portraits_generator=None,
        environment_image_generator=None,
        noteworthy_image_generator=None,
        working_dir=str(working_dir),
        enable_noteworthy_boundary_controls=False,
        enable_structured_state_features=False,
        enable_full_dictionary_tracking=False,
        save_training_data=False,
    )
    manager.character_memory = [
        _validate_model(CharacterMemoryEntry, entry)
        for entry in _registry_entries(sample, "character")
    ]
    manager.environment_memory = [
        _validate_model(EnvironmentMemoryEntry, entry)
        for entry in _registry_entries(sample, "environment")
    ]
    manager.style_memory = [
        _validate_model(StyleMemoryEntry, entry)
        for entry in _registry_entries(sample, "style")
    ]
    manager.noteworthy_memory = [
        _validate_model(NoteworthyMemoryEntry, entry)
        for entry in _registry_entries(sample, "noteworthy")
    ]
    return manager


def full_shot_descriptions(sample: Mapping[str, Any]) -> list[ShotDescription]:
    shot_dir = Path(str((sample.get("source_paths") or {}).get("shot_dir") or ""))
    shot_idx = int(sample.get("shot_idx") or 0)
    paths = sorted(
        shot_dir.parent.glob("*/shot_description.json"),
        key=lambda item: int(item.parent.name),
    )
    if not paths:
        raise FileNotFoundError(f"no shot descriptions under {shot_dir.parent}")
    shot_rows = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    # Production retriever falls back to the storyboard that existed immediately
    # before the current retriever write. The final per-shot JSON files in this
    # Gemini capture have already been overwritten by the teacher retriever, so
    # using their planning fields would leak the teacher plan through controller
    # fallback. Archive storyboards omit detailed generation fields, so merge
    # only the six retriever planning fields into the complete per-shot records.
    archives = sorted(
        (shot_dir.parents[1] / "storyboard_archive").glob(
            f"storyboard_pre_shot{shot_idx}_*.json"
        )
    )
    if archives:
        raw = json.loads(archives[-1].read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"pre-retriever storyboard is not a list: {archives[-1]}")
        archived = {
            int(value["idx"]): value
            for value in raw
            if isinstance(value, Mapping) and value.get("idx") is not None
        }
        planning_defaults = {
            "env_idx": None,
            "visible_character_idxs": [],
            "noteworthy_idxs": [],
            "character_state_map": {},
            "env_state_map": {},
            "noteworthy_state_map": {},
        }
        for row in shot_rows:
            previous = archived.get(int(row["idx"]))
            if previous is None:
                raise ValueError(
                    f"pre-retriever storyboard is missing shot {row['idx']}: {archives[-1]}"
                )
            for field, default in planning_defaults.items():
                row[field] = copy.deepcopy(previous.get(field, default))
    shots = [_validate_model(ShotDescription, row) for row in shot_rows]
    if [shot.idx for shot in shots] != list(range(len(shots))):
        raise ValueError("shot description indices are not contiguous from zero")
    return shots


def _token_counter(actor: TransformersSegmentActor):
    def count(text: str) -> int:
        return len(actor.processor.tokenizer.encode(text, add_special_tokens=False))
    return count


_WRITE_DECISION_ALIASES = frozenset({"ADD", "UPDATE", "DELETE"})


def _canonicalize_fixed_slot_decisions(data: Any) -> tuple[Any, list[dict[str, str]]]:
    """Deterministically repair only unambiguous WRITE decision aliases.

    Small VLMs frequently copy ``writes[].op`` into the enclosing decision and
    emit ``ADD``/``UPDATE``/``DELETE`` instead of ``WRITE``.  When that slot has
    a non-empty writes list, the intended gate is unambiguous, so canonicalize
    the decision without asking the model to generate a second completion.

    Contradictory or structurally incomplete slots remain invalid.  In
    particular, this function never invents writes, drops writes to satisfy a
    KEEP, or infers a decision when no attributable decision token exists.
    """

    if not isinstance(data, dict):
        return data, []
    canonical = copy.deepcopy(data)
    events: list[dict[str, str]] = []
    for category in JUDGED_CATEGORIES:
        slot = canonical.get(category)
        if not isinstance(slot, dict):
            continue
        raw_decision = str(slot.get("decision") or "").strip().upper()
        writes = slot.get("writes")
        if raw_decision in _WRITE_DECISION_ALIASES and isinstance(writes, list) and writes:
            slot["decision"] = "WRITE"
            events.append({
                "category": category,
                "from": raw_decision,
                "to": "WRITE",
                "reason": "nonempty_writes_with_operation_decision_alias",
            })
    return canonical, events


def parse_fixed_slot_writer_response(text: str) -> dict[str, Any]:
    """Parse once, then apply conservative deterministic canonicalization."""

    try:
        parsed = _loose_json(text)
    except Exception as exc:
        return {
            "json_valid": False,
            "schema_valid": False,
            "raw_schema_valid": False,
            "parse_error": f"{type(exc).__name__}: {exc}",
            "raw_response": None,
            "canonical_response": None,
            "canonicalization_events": [],
            "raw_slot_errors": ["response is not valid JSON"],
            "raw_writes": [],
            "fixed_slots": {},
            "slot_errors": ["response is not valid JSON"],
        }
    raw_normalized = _normalize_fixed_slot_writer_output(parsed)
    canonical, canonicalization_events = _canonicalize_fixed_slot_decisions(parsed)
    normalized = _normalize_fixed_slot_writer_output(canonical)
    writes = normalized.get("writes") or []
    slot_errors = list(normalized.get("slot_errors") or [])
    return {
        "json_valid": True,
        "schema_valid": not slot_errors,
        "raw_schema_valid": not bool(raw_normalized.get("slot_errors")),
        "parse_error": "",
        "raw_response": copy.deepcopy(parsed),
        "canonical_response": copy.deepcopy(canonical),
        "canonicalization_events": canonicalization_events,
        "raw_slot_errors": list(raw_normalized.get("slot_errors") or []),
        "raw_writes": copy.deepcopy(writes),
        "fixed_slots": copy.deepcopy(normalized.get("fixed_slots") or {}),
        "slot_errors": slot_errors,
    }


async def _generate_json_once(
    actor: TransformersSegmentActor,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int,
) -> tuple[str, dict[str, Any], list[str]]:
    """Generate exactly one attributable writer completion.

    Invalid JSON or an invalid canonical contract fails closed. Dynamic
    sampling may replace the prompt group, but this rollout never asks the
    policy to repair its own answer under a different prompt.
    """

    text = await actor.generate(
        copy.deepcopy(list(messages)),
        stage="writer",
        max_new_tokens=max_new_tokens,
    )
    return text, parse_fixed_slot_writer_response(text), [text]


_SECOND_MOSAIC = re.compile(r"^sec(?P<second>\d+)\.png$", re.IGNORECASE)


def direct_evidence_paths(row: Mapping[str, Any]) -> dict[int, list[str]]:
    """Reuse the exact per-second mosaics visible to the direct writer call.

    Production resolves evidence seconds to raw frames before image
    materialization.  The rollout uses logical text-only
    materialization, so the already-visible per-second mosaic is the stable
    existing path used only to satisfy the same Controller provenance check.
    """

    out: dict[int, list[str]] = {}
    for raw in row.get("writer_images") or []:
        path = Path(str(raw))
        match = _SECOND_MOSAIC.match(path.name)
        if match and path.is_file():
            out.setdefault(int(match.group("second")), []).append(str(path))
    return out


def _merge_reasons(report: ConstraintReport, extra: Sequence[str]) -> ConstraintReport:
    reasons = tuple(dict.fromkeys([*report.reasons, *[item for item in extra if item]]))
    return replace(report, valid=not reasons, reasons=reasons)


@dataclass(frozen=True)
class OutcomeScores:
    reward: float
    full_reward: float
    character: float
    environment: float
    noteworthy: float
    judge_character: float
    judge_environment: float
    judge_noteworthy: float
    reward_mask_character: float
    reward_mask_environment: float
    reward_mask_noteworthy: float
    policy_valid: float
    downstream_valid: float
    outcome_mask: float

    def as_dict(self) -> dict[str, float]:
        return dict(vars(self))


@dataclass
class PreparedTrajectory:
    rollout_index: int
    sample_id: str
    sample: dict[str, Any]
    sample_kind: str
    active_category_mask: dict[str, int]
    slot_supervision_mask: dict[str, int]
    raw_write_mutation_mask: dict[str, int]
    executed_mutation_mask: dict[str, int]
    execution_complete_mask: dict[str, int]
    duplicate_state_description_mask: dict[str, int]
    duplicate_state_description_provenance: dict[str, Any]
    actor: TransformersSegmentActor
    manager: TextOnlyAgenticMemoryManager
    workspace: Path
    segments: list[PolicySegment]
    writer_policy_segment_index: int
    policy_writer_text: str
    policy_fixed_slot_contract_valid: bool
    writer_text: str
    writer_outcome: dict[str, Any]
    slot_decisions: dict[str, str]
    fixed_slot_contract_valid: bool
    token_credit: FixedSlotTokenCredit | None
    token_credit_error: str
    executed_actions: list[dict[str, Any]]
    apply_failures: list[dict[str, Any]]
    before_bank: dict[str, Any]
    final_bank: dict[str, Any]
    constraints: ConstraintReport
    pipeline_valid: bool
    shareable_no_action: bool
    policy_invalid_reason: str = ""


@dataclass(frozen=True)
class DownstreamOutcome:
    scores: OutcomeScores
    final_plan: dict[str, Any]
    applied_plan: tuple[dict[str, Any], ...]
    selected_references: dict[str, Any]
    action_linked_provenance: dict[str, Any]
    judge: dict[str, Any]
    usage: Any | None
    invalid_reason: str = ""
    infrastructure_error: str = ""


@dataclass
class TrajectoryResult:
    rollout_index: int
    sample_id: str
    sample_kind: str
    active_category_mask: dict[str, int]
    slot_supervision_mask: dict[str, int]
    raw_write_mutation_mask: dict[str, int]
    executed_mutation_mask: dict[str, int]
    execution_complete_mask: dict[str, int]
    duplicate_state_description_mask: dict[str, int]
    duplicate_state_description_provenance: dict[str, Any]
    segments: list[PolicySegment]
    writer_policy_segment_index: int
    policy_writer_text: str
    policy_fixed_slot_contract_valid: bool
    scores: OutcomeScores
    layer_rewards: dict[str, dict[str, float]]
    layer_valid_masks: dict[str, dict[str, float]]
    slot_decisions: dict[str, str]
    fixed_slot_contract_valid: bool
    token_credit: FixedSlotTokenCredit | None
    token_credit_error: str
    writer_text: str
    writer_outcome: dict[str, Any]
    executed_actions: list[dict[str, Any]]
    candidate_bank: dict[str, Any]
    constraints: ConstraintReport
    final_plan: dict[str, Any]
    applied_plan: list[dict[str, Any]]
    selected_references: dict[str, Any]
    action_linked_provenance: dict[str, Any]
    action_linked_reference_mask: dict[str, int]
    judge: dict[str, Any]
    judge_usage: Any | None
    downstream_source_rollout: int
    shared_no_action: bool
    policy_invalid_reason: str = ""
    infrastructure_error: str = ""


async def prepare_trajectory(
    row: Mapping[str, Any], actor: TransformersSegmentActor, *, rollout_index: int,
    limits: PolicyLimits, workspace_root: str | Path, writer_max_tokens: int,
) -> PreparedTrajectory:
    sample = resolved_runtime_sample(row["source_sample_path"], row["capture_root"])
    sample["source_paths"]["shot_dir"] = str(Path(sample["source_paths"]["shot_dir"]).resolve())
    sample_id = str(row["sample_id"])
    target = row.get("category_reward_target") or {}
    sample_kind = str(target.get("sample_kind") or "")
    lineage_active_mask = {
        category: int((target.get("active_category_mask") or {}).get(category, 0))
        for category in JUDGED_CATEGORIES
    }
    if sample_kind not in {"material_transition", "preservation_control"}:
        raise ValueError(f"{sample_id}: invalid sample kind {sample_kind!r}")
    active_category_mask = teacher_update_mask(sample_kind, lineage_active_mask)
    slot_supervision_mask = {
        category: int((target.get("slot_supervision_mask") or {}).get(category, 1))
        for category in JUDGED_CATEGORIES
    }
    if any(value not in {0, 1} for value in slot_supervision_mask.values()):
        raise ValueError(f"{sample_id}: invalid slot supervision mask")
    root = Path(workspace_root)
    root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix=f"rollout_{rollout_index:02d}_", dir=root))
    request_messages = copy.deepcopy(row["writer_messages"])
    first_writer_segment_index = len(actor.segments)
    writer_text, parsed, generation_attempts = (
        await _generate_json_once(
            actor,
            request_messages,
            max_new_tokens=writer_max_tokens,
        )
    )
    if not generation_attempts or len(actor.segments) <= first_writer_segment_index:
        raise RuntimeError("writer generation produced no attributable completion")
    policy_writer_text = generation_attempts[0]
    policy_parsed = parse_fixed_slot_writer_response(policy_writer_text)
    json_parse_retry_count = max(0, len(generation_attempts) - 1)
    initial_contract_valid = bool(
        policy_parsed["json_valid"] and policy_parsed["raw_schema_valid"]
    )
    policy_contract_valid = bool(
        policy_parsed["json_valid"] and policy_parsed["schema_valid"]
    )
    contract_response_attempts = (
        [copy.deepcopy(parsed.get("raw_response"))]
        if parsed["json_valid"]
        else []
    )
    # Each rollout has exactly one writer completion. Conservative deterministic
    # canonicalization supplies the execution ABI without any model retry.
    writer_policy_segment_index = first_writer_segment_index
    contract_valid = bool(parsed["json_valid"] and parsed["schema_valid"])
    token_credit: FixedSlotTokenCredit | None = None
    token_credit_error = ""
    if policy_contract_valid:
        try:
            segment = actor.segments[writer_policy_segment_index]
            token_credit = build_fixed_slot_token_credit(
                text=policy_writer_text,
                response_ids=segment.response_ids,
                tokenizer=actor.processor.tokenizer,
            )
        except JsonSpanError as exc:
            token_credit_error = str(exc)
    raw_model = FrozenRawChatModel(actor)
    manager = build_manager(sample, raw_model, workspace)
    before_bank = manager_bank(manager)
    parse_valid = contract_valid
    raw_writes = list(parsed["raw_writes"])
    state_maps = copy.deepcopy(sample.get("state_maps") or {})
    duration_sec = int(
        (sample.get("current_shot_context") or {}).get("duration_sec") or 5
    )
    controller_result = manager._validate_writer_writes(
        raw_writes=raw_writes,
        state_maps=state_maps,
        duration_sec=duration_sec,
    )
    executed, apply_failures = await manager.apply_rollout_writes(
        work_items=controller_result["work_items"],
        kept_per_second=direct_evidence_paths(row),
        shot_idx=int(sample.get("shot_idx") or 0),
        style=_style_text(manager),
    )
    rejected = [*controller_result["rejected_writes"], *apply_failures]
    final_bank = manager_bank(manager)
    report = evaluate_policy_constraints(
        before_bank=before_bank, final_bank=final_bank,
        policy_outputs=raw_writes,
        executed_actions=executed,
        apply_failures=apply_failures, limits=limits, token_count=_token_counter(actor),
    )
    report = _merge_reasons(
        report, [] if parse_valid else ["writer_direct_schema_invalid"]
    )
    valid = bool(parse_valid and report.valid)
    shareable = bool(valid and is_shareable_no_action(
        before_bank=before_bank, final_bank=final_bank,
        executed_actions=executed, apply_failures=apply_failures,
    ))
    writer_outcome = {
        **parsed,
        "validated_writes": copy.deepcopy(
            controller_result["validated_writes"]
        ),
        "controller_resolutions": copy.deepcopy(
            controller_result["controller_resolutions"]
        ),
        "rejected_writes": copy.deepcopy(rejected),
        "raw_write_count": len(raw_writes),
        "validated_write_count": len(controller_result["validated_writes"]),
        "executed_write_count": len(executed),
        "rejected_write_count": len(rejected),
        "initial_fixed_slot_contract_valid": initial_contract_valid,
        "initial_canonical_fixed_slot_contract_valid": policy_contract_valid,
        "fixed_slot_contract_valid": contract_valid,
        "contract_retry_count": 0,
        "llm_contract_repair_disabled": True,
        "repair_completion_policy_credit": False,
        "deterministic_canonicalization_applied": bool(
            policy_parsed.get("canonicalization_events")
        ),
        "deterministic_canonicalization_events": copy.deepcopy(
            policy_parsed.get("canonicalization_events") or []
        ),
        "final_canonicalization_events": copy.deepcopy(
            parsed.get("canonicalization_events") or []
        ),
        "json_generation_attempt_count": len(generation_attempts),
        "json_parse_retry_count": json_parse_retry_count,
        "raw_response_attempts": contract_response_attempts,
        "raw_generation_attempts": generation_attempts,
        "token_credit_valid": token_credit is not None,
        "token_credit_error": token_credit_error,
    }
    slots = parsed.get("fixed_slots") or {}
    slot_decisions = {
        category: str((slots.get(category) or {}).get("decision") or "KEEP").upper()
        for category in JUDGED_CATEGORIES
    }
    declared_write_counts = {
        category: len((slots.get(category) or {}).get("writes") or [])
        for category in JUDGED_CATEGORIES
    }
    executed_write_counts = {
        category: sum(
            str((item.get("final_action") or {}).get("memory_type") or "").lower()
            == category
            and str((item.get("final_action") or {}).get("action_type") or "").upper()
            in {"ADD", "UPDATE", "DELETE"}
            for item in executed
        )
        for category in JUDGED_CATEGORIES
    }
    execution_complete_mask = {
        category: int(
            declared_write_counts[category] > 0
            and declared_write_counts[category] == executed_write_counts[category]
        )
        for category in JUDGED_CATEGORIES
    }
    writer_outcome["declared_write_count_by_category"] = declared_write_counts
    writer_outcome["executed_write_count_by_category"] = executed_write_counts
    writer_outcome["execution_complete_mask"] = execution_complete_mask
    raw_mutations = direct_write_mutation_mask(raw_writes)
    applied_mutations = build_executed_mutation_mask(executed)
    duplicate_provenance = duplicate_state_description_provenance(
        before_bank=before_bank,
        executed_actions=executed,
    )
    return PreparedTrajectory(
        rollout_index=rollout_index, sample_id=sample_id, sample=sample,
        sample_kind=sample_kind, active_category_mask=active_category_mask,
        slot_supervision_mask=slot_supervision_mask,
        raw_write_mutation_mask=raw_mutations,
        executed_mutation_mask=applied_mutations,
        execution_complete_mask=execution_complete_mask,
        duplicate_state_description_mask=dict(
            duplicate_provenance["category_mask"]
        ),
        duplicate_state_description_provenance=duplicate_provenance,
        actor=actor, manager=manager, workspace=workspace,
        segments=list(actor.segments),
        writer_policy_segment_index=writer_policy_segment_index,
        policy_writer_text=policy_writer_text,
        policy_fixed_slot_contract_valid=policy_contract_valid,
        writer_text=writer_text,
        writer_outcome=writer_outcome, executed_actions=executed,
        slot_decisions=slot_decisions,
        fixed_slot_contract_valid=contract_valid,
        token_credit=token_credit,
        token_credit_error=token_credit_error,
        apply_failures=apply_failures, before_bank=before_bank, final_bank=final_bank,
        constraints=report, pipeline_valid=valid, shareable_no_action=shareable,
        policy_invalid_reason=";".join(report.reasons),
    )


def _zero(
    *, policy_valid: bool, reason: str,
    active_category_mask: Mapping[str, Any] | None = None,
    mask: bool = True, infrastructure: str = "",
    action_linked_provenance: Mapping[str, Any] | None = None,
) -> DownstreamOutcome:
    active = {
        category: int((active_category_mask or {}).get(category, 0))
        for category in JUDGED_CATEGORIES
    }
    return DownstreamOutcome(
        scores=OutcomeScores(
            reward=0.0, full_reward=0.0,
            character=0.0, environment=0.0, noteworthy=0.0,
            judge_character=0.0, judge_environment=0.0, judge_noteworthy=0.0,
            reward_mask_character=float(active["character"]),
            reward_mask_environment=float(active["environment"]),
            reward_mask_noteworthy=float(active["noteworthy"]),
            policy_valid=float(policy_valid), downstream_valid=0.0,
            outcome_mask=float(mask),
        ),
        final_plan={}, applied_plan=(), selected_references={},
        action_linked_provenance=copy.deepcopy(dict(
            action_linked_provenance
            or {
                "created_state_refs": [],
                "selected_state_refs": [],
                "linked_state_refs": [],
                "category_mask": {category: 0 for category in JUDGED_CATEGORIES},
                "created_count": {category: 0 for category in JUDGED_CATEGORIES},
                "linked_count": {category: 0 for category in JUDGED_CATEGORIES},
                "fully_linked_category_mask": {
                    category: 0 for category in JUDGED_CATEGORIES
                },
            }
        )),
        judge={}, usage=None,
        invalid_reason=reason, infrastructure_error=infrastructure,
    )


async def execute_frozen_downstream(
    prepared: PreparedTrajectory, *, evaluator: TeacherReferenceEvaluator,
    teacher_feature_set: Mapping[str, Any], context: Mapping[str, Any],
) -> DownstreamOutcome:
    if not prepared.pipeline_valid:
        return _zero(
            policy_valid=False, reason=prepared.policy_invalid_reason,
            active_category_mask=prepared.active_category_mask,
        )
    manager = prepared.manager
    manager.chat_model.set_stage("retriever")
    shot_idx = int(prepared.sample.get("shot_idx") or 0)
    shots = full_shot_descriptions(prepared.sample)
    if shot_idx + 1 >= len(shots):
        return _zero(
            policy_valid=True, reason="sample_has_no_next_shot",
            active_category_mask=prepared.active_category_mask,
        )
    material = []
    for item in prepared.executed_actions:
        action_type = str((item.get("final_action") or {}).get("action_type") or "").upper()
        if action_type in {"ADD", "UPDATE", "DELETE"}:
            material.append(copy.deepcopy(item))
    retriever = await manager._retriever_plan_next_shot_direct(
        shot_idx=shot_idx,
        shot_descriptions=shots,
        executed_actions=material,
    )
    plan = dict((retriever or {}).get("next_shot_plan") or {})
    applied = manager._apply_next_shot_plan(shots, plan, current_shot_idx=shot_idx)
    if not applied:
        return _zero(
            policy_valid=True, reason="frozen_retriever_plan_not_applied",
            active_category_mask=prepared.active_category_mask,
        )
    # Match the production post-retriever logical-bank transition.  This does
    # not affect the explicit next-shot state maps used by the Judge, but it
    # keeps active_state_idx consistent with production for trajectory audits.
    manager._sync_active_state_idx_after_retriever(shot_idx, shots)
    next_shot = shots[shot_idx + 1]
    try:
        selected = selected_reference_package(manager, next_shot)
    except (TypeError, ValueError) as exc:
        return _zero(
            policy_valid=True, reason=f"selected_reference_resolution:{exc}",
            active_category_mask=prepared.active_category_mask,
        )
    created_state_refs = manager._retriever_direct_created_state_refs(material)
    selected_state_refs = {
        (
            str(item["type"]),
            int(item["idx"]),
            int(item["state_idx"]),
        )
        for item in manager._retriever_plan_to_selections(plan)
    }
    action_linked = action_linked_reference_provenance(
        created_state_refs=created_state_refs,
        selected_state_refs=selected_state_refs,
    )
    lazy_judge = positive_payload_judge_plan(
        teacher_mask=prepared.active_category_mask,
        supervision_mask=prepared.slot_supervision_mask,
        decisions=prepared.slot_decisions,
        executed_mask=prepared.executed_mutation_mask,
        duplicate_description_mask=prepared.duplicate_state_description_mask,
        fully_action_linked_mask=action_linked["fully_linked_category_mask"],
        execution_complete_mask=prepared.execution_complete_mask,
        contract_valid=bool(
            prepared.policy_fixed_slot_contract_valid
            and prepared.token_credit is not None
        ),
    )
    try:
        judge: TeacherReferenceOutcome = await evaluator.score(
            teacher_feature_set=teacher_feature_set,
            candidate_references=selected,
            context={**dict(context), "sample_id": prepared.sample_id,
                     "rollout": prepared.rollout_index},
            judge_categories=lazy_judge["eligible_categories"],
            skipped_reasons=lazy_judge["skipped_categories"],
        )
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _zero(
            policy_valid=True, reason="", mask=False, infrastructure=error,
            active_category_mask=prepared.active_category_mask,
            action_linked_provenance=action_linked,
        )
    reward = judge.reward
    return DownstreamOutcome(
        scores=OutcomeScores(
            reward=reward.reward, full_reward=reward.reward,
            character=reward.character, environment=reward.environment,
            noteworthy=reward.noteworthy,
            judge_character=reward.character,
            judge_environment=reward.environment,
            judge_noteworthy=reward.noteworthy,
            reward_mask_character=float(prepared.active_category_mask["character"]),
            reward_mask_environment=float(prepared.active_category_mask["environment"]),
            reward_mask_noteworthy=float(prepared.active_category_mask["noteworthy"]),
            policy_valid=1.0, downstream_valid=1.0, outcome_mask=1.0,
        ),
        final_plan=plan,
        applied_plan=tuple(applied),
        selected_references=selected,
        action_linked_provenance=action_linked,
        judge=judge.as_dict(),
        usage=judge.usage,
    )


def _finish(
    prepared: PreparedTrajectory, outcome: DownstreamOutcome, *, source: int, shared: bool
) -> TrajectoryResult:
    alias = shared and prepared.rollout_index != source
    judge_rewards = {
        category: float(getattr(outcome.scores, f"judge_{category}"))
        for category in JUDGED_CATEGORIES
    }
    category_rewards, category_valid_masks = tiered_category_rewards(
        teacher_mask=prepared.active_category_mask,
        judge_rewards=judge_rewards,
        executed_mask=prepared.executed_mutation_mask,
        action_linked_mask=outcome.action_linked_provenance["category_mask"],
        duplicate_description_mask=prepared.duplicate_state_description_mask,
        policy_valid=prepared.pipeline_valid,
        update_judge_available=bool(outcome.scores.outcome_mask),
    )
    scalar_reward, scalar_valid = balanced_scalar_reward(
        category_rewards=category_rewards,
        teacher_mask=prepared.active_category_mask,
        category_valid_masks=category_valid_masks,
    )
    fully_linked = outcome.action_linked_provenance.get(
        "fully_linked_category_mask",
        outcome.action_linked_provenance["category_mask"],
    )
    layer_rewards, layer_valid_masks = fixed_slot_layer_rewards(
        teacher_mask=prepared.active_category_mask,
        decisions=prepared.slot_decisions,
        category_quality_rewards=category_rewards,
        category_quality_valid_masks=category_valid_masks,
        fully_action_linked_mask=fully_linked,
        execution_complete_mask=prepared.execution_complete_mask,
        contract_valid=bool(
            prepared.policy_fixed_slot_contract_valid
            and prepared.token_credit is not None
        ),
        supervision_mask=prepared.slot_supervision_mask,
    )
    final_scores = replace(
        outcome.scores,
        reward=scalar_reward,
        full_reward=float(
            bool(scalar_valid)
            and all(value == 1.0 for value in category_rewards.values())
        ),
        character=category_rewards["character"],
        environment=category_rewards["environment"],
        noteworthy=category_rewards["noteworthy"],
        reward_mask_character=category_valid_masks["character"],
        reward_mask_environment=category_valid_masks["environment"],
        reward_mask_noteworthy=category_valid_masks["noteworthy"],
    )
    result = TrajectoryResult(
        rollout_index=prepared.rollout_index, sample_id=prepared.sample_id,
        sample_kind=prepared.sample_kind,
        active_category_mask=dict(prepared.active_category_mask),
        slot_supervision_mask=dict(prepared.slot_supervision_mask),
        raw_write_mutation_mask=dict(prepared.raw_write_mutation_mask),
        executed_mutation_mask=dict(prepared.executed_mutation_mask),
        execution_complete_mask=dict(prepared.execution_complete_mask),
        duplicate_state_description_mask=dict(
            prepared.duplicate_state_description_mask
        ),
        duplicate_state_description_provenance=copy.deepcopy(
            prepared.duplicate_state_description_provenance
        ),
        segments=prepared.segments,
        writer_policy_segment_index=prepared.writer_policy_segment_index,
        policy_writer_text=prepared.policy_writer_text,
        policy_fixed_slot_contract_valid=(
            prepared.policy_fixed_slot_contract_valid
        ),
        scores=final_scores,
        layer_rewards=layer_rewards,
        layer_valid_masks=layer_valid_masks,
        slot_decisions=dict(prepared.slot_decisions),
        fixed_slot_contract_valid=prepared.fixed_slot_contract_valid,
        token_credit=prepared.token_credit,
        token_credit_error=prepared.token_credit_error,
        writer_text=prepared.writer_text, writer_outcome=prepared.writer_outcome,
        executed_actions=prepared.executed_actions, candidate_bank=prepared.final_bank,
        constraints=prepared.constraints, final_plan=outcome.final_plan,
        applied_plan=list(outcome.applied_plan),
        selected_references=outcome.selected_references, judge=outcome.judge,
        action_linked_provenance=copy.deepcopy(outcome.action_linked_provenance),
        action_linked_reference_mask=dict(
            outcome.action_linked_provenance["category_mask"]
        ),
        judge_usage=None if alias else outcome.usage,
        downstream_source_rollout=source, shared_no_action=shared,
        policy_invalid_reason=prepared.policy_invalid_reason or outcome.invalid_reason,
        infrastructure_error=outcome.infrastructure_error,
    )
    (prepared.workspace / "trajectory_summary.json").write_text(
        json.dumps({
            "sample_id": result.sample_id, "rollout_index": result.rollout_index,
            "sample_kind": result.sample_kind,
            "active_category_mask": result.active_category_mask,
            "teacher_update_mask": result.active_category_mask,
            "slot_supervision_mask": result.slot_supervision_mask,
            "slot_decisions": result.slot_decisions,
            "fixed_slot_contract_valid": result.fixed_slot_contract_valid,
            "token_credit_error": result.token_credit_error,
            "layer_rewards": result.layer_rewards,
            "layer_valid_masks": result.layer_valid_masks,
            "raw_write_mutation_mask": result.raw_write_mutation_mask,
            "executed_mutation_mask": result.executed_mutation_mask,
            "execution_complete_mask": result.execution_complete_mask,
            "duplicate_state_description_mask": (
                result.duplicate_state_description_mask
            ),
            "duplicate_state_description_provenance": (
                result.duplicate_state_description_provenance
            ),
            "action_linked_reference_mask": result.action_linked_reference_mask,
            "action_linked_provenance": result.action_linked_provenance,
            "scores": result.scores.as_dict(),
            "constraints": result.constraints.as_dict(),
            "executed_actions": result.executed_actions,
            "writer_outcome": result.writer_outcome,
            "final_plan": result.final_plan,
            "selected_references": result.selected_references,
            "judge": result.judge,
            "policy_invalid_reason": result.policy_invalid_reason,
            "infrastructure_error": result.infrastructure_error,
        }, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return result


async def execute_group(
    row: Mapping[str, Any], actors: Sequence[TransformersSegmentActor], *,
    evaluator: TeacherReferenceEvaluator,
    teacher_feature_set: Mapping[str, Any], limits: PolicyLimits,
    workspace_root: str | Path, context: Mapping[str, Any],
    writer_max_tokens: int = 1536,
) -> list[TrajectoryResult]:
    prepared = list(await asyncio.gather(*(
        prepare_trajectory(
            row, actor, rollout_index=index, limits=limits,
            workspace_root=workspace_root, writer_max_tokens=writer_max_tokens,
        )
        for index, actor in enumerate(actors)
    )))
    outcomes: dict[int, tuple[DownstreamOutcome, int, bool]] = {}
    for item in prepared:
        if not item.pipeline_valid:
            outcomes[item.rollout_index] = (
                _zero(
                    policy_valid=False, reason=item.policy_invalid_reason,
                    active_category_mask=item.active_category_mask,
                ),
                item.rollout_index, False,
            )
    no_action = [item for item in prepared if item.shareable_no_action]
    if no_action:
        source = no_action[0]
        shared_outcome = await execute_frozen_downstream(
            source, evaluator=evaluator, teacher_feature_set=teacher_feature_set,
            context={**dict(context), "rollout": source.rollout_index},
        )
        for item in no_action:
            outcomes[item.rollout_index] = (
                shared_outcome, source.rollout_index, len(no_action) > 1
            )
    action_items = [
        item for item in prepared if item.pipeline_valid and not item.shareable_no_action
    ]
    action_outcomes = await asyncio.gather(*(
        execute_frozen_downstream(
            item, evaluator=evaluator, teacher_feature_set=teacher_feature_set,
            context={**dict(context), "rollout": item.rollout_index},
        )
        for item in action_items
    ))
    for item, outcome in zip(action_items, action_outcomes, strict=True):
        outcomes[item.rollout_index] = (outcome, item.rollout_index, False)
    return [
        _finish(item, outcomes[item.rollout_index][0],
                source=outcomes[item.rollout_index][1],
                shared=outcomes[item.rollout_index][2])
        for item in prepared
    ]
