"""``deflect.utils.other``: training-preparation and mixed-precision helpers."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from deflect import DeflectModel, TransportConfig, cast_mixed_precision_params, prepare_model_for_deflect_training


class _CheckpointableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.checkpointing = False

    def gradient_checkpointing_enable(self) -> None:
        self.checkpointing = True


def test_prepare_freezes_all_parameters() -> None:
    model = _CheckpointableModel()
    returned = prepare_model_for_deflect_training(model)
    assert returned is model
    assert not any(p.requires_grad for p in model.parameters())
    assert model.checkpointing is False


def test_prepare_enables_gradient_checkpointing_when_requested() -> None:
    model = _CheckpointableModel()
    prepare_model_for_deflect_training(model, use_gradient_checkpointing=True)
    assert model.checkpointing is True


def test_prepare_tolerates_models_without_checkpointing() -> None:
    model = nn.Linear(4, 4)
    prepare_model_for_deflect_training(model, use_gradient_checkpointing=True)
    assert not any(p.requires_grad for p in model.parameters())


# ---------------------------------------------------------------------- cast_mixed_precision_params


def test_cast_mixed_precision_upcasts_trainable_to_fp32(vit) -> None:
    """``cast_mixed_precision_params`` actively casts trainable params to fp32."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    # Demote trainable to bf16 to verify the upcast actually fires.
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.bfloat16)
    cast_mixed_precision_params(model, dtype=torch.bfloat16)
    for p in model.parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32
        else:
            assert p.dtype == torch.bfloat16


def test_cast_mixed_precision_forward_requires_amp(vit) -> None:
    """After casting, the eager (no-AMP) dual-stream forward raises a clear dtype
    error rather than silently producing wrong results. This is the PEFT contract:
    the mixed-dtype model is meant to be driven under automatic mixed precision.
    """
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    cast_mixed_precision_params(model, dtype=torch.bfloat16)

    torch.manual_seed(0)
    lr = torch.randn(1, 5, 16)
    torch.manual_seed(1)
    hr = tuner.preprocess_hr(lr, torch.randn_like(lr))
    with pytest.raises(RuntimeError, match="dtype"):
        vit.blocks[0](lr, hr)
