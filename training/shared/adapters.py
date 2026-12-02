"""Audit initial LoRA trainability and reference logits."""


from __future__ import annotations
from typing import Any
import torch
from peft import PeftModel
from transformers import AutoProcessor


def _adapter_audit_logits(
    model: PeftModel, processor: AutoProcessor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = processor(
        text=["SFT and GRPO adapter initialization audit."],
        padding=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            actor = model(**inputs, use_cache=False, logits_to_keep=1).logits.float().cpu()
            with model.disable_adapter():
                reference = (
                    model(**inputs, use_cache=False, logits_to_keep=1)
                    .logits.float()
                    .cpu()
                )
    finally:
        if was_training:
            model.train()
    return actor, reference


def _verify_new_adapter(
    model: PeftModel,
    processor: AutoProcessor,
    device: torch.device,
) -> tuple[dict[str, Any], torch.Tensor]:
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    unexpected = [name for name in trainable if "lora_" not in name]
    visual = [name for name in trainable if "visual" in name.lower()]
    b_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and "lora_B" in name
    ]
    nonzero_b = [
        name for name, parameter in b_parameters if int(torch.count_nonzero(parameter).item())
    ]
    if unexpected or visual or not b_parameters or nonzero_b:
        raise RuntimeError(
            "invalid GRPO adapter initialization: "
            f"unexpected={unexpected[:5]}, visual={visual[:5]}, "
            f"b_count={len(b_parameters)}, nonzero_b={nonzero_b[:5]}"
        )
    actor, reference = _adapter_audit_logits(model, processor, device)
    initial_max_diff = float((actor - reference).abs().max().item())
    if initial_max_diff > 1e-5:
        raise RuntimeError(f"step-0 adapter is not a no-op: max diff={initial_max_diff}")
    return (
        {
            "trainable_parameter_names": trainable,
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "visual_trainable_parameter_count": 0,
            "lora_b_matrix_count": len(b_parameters),
            "lora_b_nonzero_count": 0,
            "step0_adapter_on_off_max_logit_diff": initial_max_diff,
            "step0_kl_expected": 0.0,
        },
        reference,
    )
