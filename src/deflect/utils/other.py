"""Misc utilities. Mirrors :mod:`peft.utils.other`."""

from __future__ import annotations

import torch
import torch.nn as nn


def prepare_model_for_deflect_training(
    model: nn.Module,
    use_gradient_checkpointing: bool = False,
) -> nn.Module:
    """Freeze the base model and (optionally) enable gradient checkpointing.

    Mirrors :func:`peft.utils.other.prepare_model_for_kbit_training`. Lightning
    is used for the training loop, so this stops at parameter freezing — no HF
    Trainer hooks.
    """
    for p in model.parameters():
        p.requires_grad = False
    if use_gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model


def cast_mixed_precision_params(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast non-trainable params to ``dtype``; force adapters (trainable params) to fp32 for stability.

    Mirrors :func:`peft.utils.cast_mixed_precision_params` exactly. The result
    deliberately mixes dtypes (frozen base in ``dtype``, trainable adapters in
    fp32) to cut memory while keeping training stable, and — as in PEFT — is meant
    to be driven by automatic mixed precision (Lightning's AMP / ``torch.autocast``
    on GPU). Run eagerly without AMP, the dual-stream forward raises a
    dtype-mismatch ``RuntimeError`` where the low- and high-resolution streams
    meet; this is the PEFT contract, not a deflect-specific defect.
    """
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
        else:
            p.data = p.data.to(dtype)
