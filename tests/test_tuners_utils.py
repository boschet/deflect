"""``deflect.tuners.tuners_utils``: the ``BaseTuner`` / ``BaseTunerLayer`` contracts.

Exercised through the Transport tuner, the only registered method.
"""

from __future__ import annotations

import pytest
import torch
from helpers import FakeBlock

from deflect import DeflectModel, TransportConfig
from deflect.tuners.transport.layer import AdapterBlock
from deflect.tuners.tuners_utils import BaseTuner, BaseTunerLayer, TunerDict

# ---------------------------------------------------------------------- BaseTuner abstractions


def test_base_tuner_is_abstract() -> None:
    with pytest.raises(TypeError):
        BaseTuner(object(), object(), "x")  # type: ignore[abstract]


def test_set_enabled_propagates_to_blocks(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    tuner.set_enabled(False)
    assert tuner.enabled is False
    assert vit.blocks[0].enabled is False


def test_tuner_parameters_non_empty(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0, 1]))
    tuner = model.tuners["default"]
    params = list(tuner.adapter_parameters())
    assert len(params) > 0
    assert all(isinstance(p, torch.nn.Parameter) for p in params)


# ---------------------------------------------------------------------- tied parameters


def test_shared_hr_qkv_params_not_duplicated(deep_vit) -> None:
    """``shared=True`` reuses one hr_qkv across blocks; ``adapter_parameters()`` must
    yield it once (otherwise optimizers/trainable counts double-count)."""
    model = DeflectModel(deep_vit, TransportConfig(target_blocks=[0, 1, 2], shared=True))
    params = list(model.tuners["default"].adapter_parameters())
    assert len(params) == len({id(p) for p in params})


# ---------------------------------------------------------------------- BaseTunerLayer merge hooks


def test_layer_merge_and_unmerge_are_noops() -> None:
    """Activation-space layers cannot fuse into base weights: merge/unmerge change nothing."""
    adapter = AdapterBlock(FakeBlock(), num_heads=2, unfreeze=[], hidden_dim=None)
    before = {k: v.clone() for k, v in adapter.state_dict().items()}
    adapter.merge(safe_merge=True)
    adapter.unmerge()
    after = adapter.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


# ---------------------------------------------------------------------- TunerDict


def test_tuner_dict_is_a_module_dict(vit) -> None:
    """The wrapper's tuners are registered children, so their aux modules are in its tree."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    assert isinstance(model.tuners, TunerDict)
    assert isinstance(model.tuners, torch.nn.ModuleDict)
    assert dict(model.named_children())["tuners"] is model.tuners


def test_tuner_layer_requires_the_module_it_adapts() -> None:
    """``BaseTunerLayer`` keeps the adapted module as ``base_layer``; constructing it
    without one is an error (it took no arguments in 0.1.x)."""
    with pytest.raises(TypeError, match="base_layer"):
        BaseTunerLayer()  # type: ignore[call-arg]
    block = FakeBlock()
    assert BaseTunerLayer(block).get_base_layer() is block
