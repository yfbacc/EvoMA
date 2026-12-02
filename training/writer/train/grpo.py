"""Token log-probabilities and two-layer GRPO loss for the writer and retriever."""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.parallel import DistributedDataParallel

from training.shared.segments import PolicySegment
from training.shared.actor import TransformersSegmentActor


def _segment_forward_inputs(
    ddp_model: DistributedDataParallel, processor: Any, device: torch.device,
    segment: PolicySegment,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    helper = TransformersSegmentActor(
        model=ddp_model, processor=processor, device=device,
        do_sample=False, temperature=1.0, top_p=1.0,
    )
    _, prompt = helper._inputs(segment.messages)
    response = torch.tensor(segment.response_ids, device=device, dtype=torch.long).unsqueeze(0)
    input_ids = torch.cat([prompt["input_ids"], response], dim=1)
    attention = torch.cat([
        prompt["attention_mask"],
        torch.ones_like(response, dtype=prompt["attention_mask"].dtype),
    ], dim=1)
    forward = dict(prompt)
    forward["input_ids"] = input_ids
    forward["attention_mask"] = attention
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in forward:
            extension = torch.zeros(
                response.shape, dtype=forward[key].dtype, device=device
            )
            forward[key] = torch.cat([forward[key], extension], dim=1)
    prompt_length = prompt["input_ids"].shape[1]
    positions = torch.arange(prompt_length - 1, input_ids.shape[1] - 1, device=device)
    return forward, response, positions


def segment_token_logps(
    ddp_model: DistributedDataParallel, processor: Any, device: torch.device,
    segment: PolicySegment, *, reference: bool, require_grad: bool,
) -> torch.Tensor:
    if not segment.response_ids:
        return torch.empty(0, dtype=torch.float32, device=device)
    forward, response, positions = _segment_forward_inputs(
        ddp_model, processor, device, segment
    )
    module = ddp_model.module
    grad_context = torch.enable_grad() if require_grad else torch.no_grad()
    adapter_context = module.disable_adapter() if reference else _NullContext()
    with adapter_context, grad_context:
        logits = (
            module(**forward, use_cache=False, logits_to_keep=positions).logits
            if reference
            else ddp_model(**forward, use_cache=False, logits_to_keep=positions).logits
        )
        token_logps = (
            torch.log_softmax(logits.float(), dim=-1)
            .gather(-1, response.unsqueeze(-1)).squeeze(-1)
        )
        # Every PolicySegment is a single completion.  Qwen returns a
        # leading batch dimension, whereas fixed-slot credit masks are one
        # dimensional over completion tokens.  Keep this boundary explicit:
        # silently broadcasting a [T] semantic mask over [1, T] would make
        # token ownership ambiguous and previously caused the first real
        # update to fail before optimizer.step().
        if token_logps.ndim != 2 or token_logps.shape[0] != 1:
            raise RuntimeError(
                "writer token log-probs must have shape [1, completion_tokens], "
                f"got {tuple(token_logps.shape)}"
            )
        return token_logps.squeeze(0)


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *_args):
        return False


def snapshot_old_logps(
    ddp_model: DistributedDataParallel, processor: Any, device: torch.device,
    segments: list[PolicySegment],
) -> list[torch.Tensor]:
    was_training = ddp_model.module.training
    ddp_model.module.eval()
    try:
        return [segment_token_logps(
            ddp_model, processor, device, segment,
            reference=False, require_grad=False,
        ).detach() for segment in segments]
    finally:
        if was_training:
            ddp_model.module.train()


def two_layer_grpo_segment_loss_sums(
    ddp_model: DistributedDataParallel,
    processor: Any,
    device: torch.device,
    segment: PolicySegment,
    *,
    old_logp: torch.Tensor,
    policy_terms: list[dict[str, Any]],
    clip_epsilon: float,
    kl_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Return span-balanced policy sum and one completion-wide KL sum.

    ``policy_terms`` contains disjoint token masks, one normalized advantage,
    and one fixed objective mass per category/layer. Each span is token-mean
    normalized before receiving that mass. JSON wrappers never receive policy
    credit, while KL is computed exactly once over the full completion.
    """

    with torch.no_grad():
        reference_logp = segment_token_logps(
            ddp_model, processor, device, segment,
            reference=True, require_grad=False,
        )
    current_logp = segment_token_logps(
        ddp_model, processor, device, segment,
        reference=False, require_grad=True,
    )
    if current_logp.numel() == 0:
        raise ValueError("writer completion must contain at least one token")
    if old_logp.shape != current_logp.shape:
        raise ValueError("old and current log-prob tensors must match")

    token_advantage = torch.zeros_like(current_logp)
    token_mass = torch.zeros_like(current_logp)
    occupied = torch.zeros_like(current_logp, dtype=torch.bool)
    unit_count = 0
    for term in policy_terms:
        mask = torch.as_tensor(term["token_mask"], dtype=torch.bool, device=device)
        if mask.shape != current_logp.shape:
            raise ValueError("semantic token mask does not match completion length")
        if bool((occupied & mask).any()):
            raise ValueError("category/layer policy token spans overlap")
        count = int(mask.sum().item())
        if count <= 0:
            raise ValueError("trainable category/layer span contains no token")
        mass = float(term["objective_mass"])
        if mass <= 0.0:
            raise ValueError("category/layer objective mass must be positive")
        token_advantage[mask] = float(term["advantage"])
        token_mass[mask] = mass / count
        occupied |= mask
        unit_count += 1

    log_ratio = torch.clamp(current_logp - old_logp.to(device), min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon)
    raw_surrogate = ratio * token_advantage
    clipped_surrogate = clipped_ratio * token_advantage
    surrogate = torch.minimum(raw_surrogate, clipped_surrogate)
    policy_sum = (-surrogate * token_mass).sum()

    delta = torch.clamp(reference_logp - current_logp, min=-20.0, max=20.0)
    sampled_kl = torch.clamp(torch.exp(delta) - delta - 1.0, min=-10.0, max=10.0)
    kl_sum = float(kl_coefficient) * sampled_kl.sum()
    policy_mask = occupied
    policy_ratio = ratio[policy_mask]
    policy_clipped_ratio = clipped_ratio[policy_mask]
    return policy_sum, kl_sum, {
        "loss": float(
            (
                policy_sum.detach()
                + kl_sum.detach() / max(1, current_logp.numel())
            ).item()
        ),
        "policy_loss": float(policy_sum.detach().item()),
        "actor_logp_mean": float(current_logp.detach().mean().item()),
        "sampled_entropy": float(-current_logp.detach().mean().item()),
        "old_logp_mean": float(old_logp.detach().mean().item()),
        "reference_logp_mean": float(reference_logp.detach().mean().item()),
        "ratio_mean": float(ratio.detach().mean().item()),
        "policy_ratio_mean": float(
            policy_ratio.detach().mean().item()
        ) if bool(policy_mask.any()) else 1.0,
        "clip_fraction": float(
            (clipped_surrogate[policy_mask] < raw_surrogate[policy_mask])
            .to(current_logp.dtype).mean().item()
        ) if bool(policy_mask.any()) else 0.0,
        "ratio_outside_fraction": float(
            (ratio != clipped_ratio).to(current_logp.dtype).mean().item()
        ),
        "policy_ratio_outside_fraction": float(
            (policy_ratio != policy_clipped_ratio)
            .to(current_logp.dtype).mean().item()
        ) if bool(policy_mask.any()) else 0.0,
        "kl_mean": float(sampled_kl.detach().mean().item()),
        "kl_penalty_mean": float(
            float(kl_coefficient) * sampled_kl.detach().mean().item()
        ),
        "token_count": float(current_logp.numel()),
        "policy_token_count": float(policy_mask.sum().item()),
        "wrapper_token_count": float((~policy_mask).sum().item()),
        "policy_unit_count": float(unit_count),
        "policy_objective_mass": float(token_mass.sum().item()),
    }
