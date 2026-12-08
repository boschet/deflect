"""``deflect.utils.other``: training-preparation helpers."""

from __future__ import annotations

from torch import nn

from deflect import prepare_model_for_deflect_training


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
