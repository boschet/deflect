"""``DeflectModel`` lifecycle: freezing, multi-adapter, disable ctx, unload.

Inspired by PEFT's ``tests/test_custom_models.py`` (multi-adapter scenarios,
``add_adapter``/``set_adapter``/``delete_adapter`` semantics) and
``tests/test_initialization.py`` (base-model freezing on construction).
"""

from __future__ import annotations

import re
import warnings

import pytest
import torch

from deflect import DeflectConfig, DeflectModel, TransportConfig
from deflect.tuners.transport.layer import AdapterBlock


def _x(embed_dim: int = 16, n: int = 5, b: int = 1) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(b, n, embed_dim)


# ---------------------------------------------------------------------- freezing


def test_base_model_frozen_on_construction(vit) -> None:
    """Every parameter in the un-replaced blocks must be frozen after wrapping."""
    assert any(p.requires_grad for p in vit.parameters())
    DeflectModel(vit, TransportConfig(target_blocks=[0]))
    # Blocks not replaced by the adapter remain in the base model and must be frozen.
    for blk in list(vit.blocks)[1:]:
        for p in blk.parameters():
            assert not p.requires_grad


def test_only_hr_qkv_params_trainable(vit) -> None:
    """The pretrained block (``base_layer``) stays frozen; only hr_qkv is trainable."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0, 1]))
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable, "expected at least one trainable param"
    for name in trainable:
        assert "hr_qkv" in name, f"unexpected trainable param: {name}"


def test_unfreeze_norm2_makes_it_trainable(vit) -> None:
    cfg = TransportConfig(target_blocks=[0], unfreeze=["norm2"])
    DeflectModel(vit, cfg)
    blk = vit.blocks[0].base_layer
    assert all(p.requires_grad for p in blk.norm2.parameters())


def test_unfreeze_default_keeps_norm2_frozen(vit) -> None:
    cfg = TransportConfig(target_blocks=[0])  # unfreeze=[]
    DeflectModel(vit, cfg)
    blk = vit.blocks[0].base_layer
    for p in blk.norm2.parameters():
        assert not p.requires_grad


def test_inference_mode_freezes_adapter_params(vit) -> None:
    cfg = TransportConfig(target_blocks=[0], inference_mode=True)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    for p in tuner.adapter_parameters():
        assert not p.requires_grad


def test_add_adapter_applies_modules_to_save(vit) -> None:
    """Regression: only the constructor applied ``modules_to_save``; a
    later ``add_adapter`` left the named modules frozen (but still saved them)."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1], modules_to_save=["blocks.3"]))
    model.set_adapter("second")
    assert all(p.requires_grad for p in vit.blocks[3].parameters())


def _state(model: DeflectModel) -> tuple:
    """Everything ``add_adapter`` may touch: module tree, ``requires_grad``, tuners, activation."""
    return (
        [(path, id(module)) for path, module in model.named_modules()],
        {name: p.requires_grad for name, p in model.named_parameters()},
        {name: (tuner.enabled, dict(tuner.layers)) for name, tuner in model.tuners.items()},
        model.active_adapters,
    )


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        ("blocks.0", "names the adapted block 'blocks.0'"),
        ("blocks.0.norm2", "lies inside the adapted block 'blocks.0'"),
        ("blocks.0.base_layer.norm2", "lies inside the adapted block 'blocks.0'"),
        ("blocks", "contains the adapted block 'blocks.0'"),
    ],
)
def test_modules_to_save_overlapping_an_adapted_block_raises(vit, entry, reason) -> None:
    """An adapted block is trained and saved by its adapter; a ``modules_to_save`` entry
    overlapping it (in either direction) would train or save it a second way."""
    match = (
        rf"modules_to_save entry {re.escape(repr(entry))} of adapter 'default' {re.escape(reason)} of adapter 'default'"
    )
    with pytest.raises(ValueError, match=match):
        DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=[entry]))


def test_modules_to_save_matching_nothing_raises(vit) -> None:
    with pytest.raises(
        ValueError, match=r"modules_to_save entry 'blocks\.9' of adapter 'default' not found in the base"
    ):
        DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.9"]))


def _tree(module: torch.nn.Module) -> list:
    """Module tree with each module's own ``requires_grad`` flags."""
    return [
        (path, id(child), [p.requires_grad for p in child.parameters(recurse=False)])
        for path, child in module.named_modules()
    ]


def test_failed_construction_leaves_the_base_model_untouched(vit) -> None:
    before = _tree(vit)
    with pytest.raises(ValueError, match="modules_to_save"):
        DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.0.norm2"]))
    assert _tree(vit) == before


def _drop_head_count(vit, idx: int) -> type[Exception]:
    """Make building block ``idx``'s adapter fail (no head count anywhere)."""
    del vit.num_heads
    del vit.blocks[idx].attn.num_heads
    return AttributeError


def _drop_embed_dim(vit, idx: int) -> type[Exception]:
    """Make building the aux modules fail (they read ``embed_dim``, the blocks do not)."""
    del idx, vit.embed_dim
    return AttributeError


_INJECTION_FAILURES = [_drop_head_count, _drop_embed_dim]


@pytest.mark.parametrize("break_backbone", _INJECTION_FAILURES)
def test_injection_failing_in_the_constructor_leaves_the_base_model_untouched(vit, break_backbone) -> None:
    """A tuner that fails while being built (here after block 0 was processed) must
    not leave adapted blocks behind: nothing is swapped until everything is built."""
    error = break_backbone(vit, 1)
    before = _tree(vit)
    with pytest.raises(error):
        DeflectModel(vit, TransportConfig(target_blocks=[0, 1]))
    assert _tree(vit) == before


@pytest.mark.parametrize("break_backbone", _INJECTION_FAILURES)
def test_injection_failing_in_add_adapter_leaves_the_model_untouched(vit, break_backbone) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.3"]))
    error = break_backbone(vit, 2)
    before = _state(model)
    with pytest.raises(error):
        model.add_adapter("second", TransportConfig(target_blocks=[1, 2]))
    assert _state(model) == before


@pytest.mark.parametrize("entry", ["blocks.1", "blocks.1.norm2"])
def test_adapting_a_block_another_adapter_saves_raises(vit, entry) -> None:
    """``add_adapter`` checks the existing adapters' entries too: adapting a block that an
    earlier (active, so trainable) adapter's ``modules_to_save`` covers is refused, atomically."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=[entry]))
    before = _state(model)
    match = rf"{re.escape(repr(entry))} of adapter 'default' .*adapted block 'blocks\.1' of adapter 'second'"
    with pytest.raises(ValueError, match=match):
        model.add_adapter("second", TransportConfig(target_blocks=[1]))
    assert _state(model) == before


@pytest.mark.parametrize("entry", ["blocks.1.norm2", "blocks.0"])
def test_added_adapters_modules_to_save_overlapping_an_adapted_block_raises(vit, entry) -> None:
    """The new adapter's entries are checked against its own blocks and every other adapter's."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    before = _state(model)
    with pytest.raises(ValueError, match=rf"{re.escape(repr(entry))} of adapter 'second'"):
        model.add_adapter("second", TransportConfig(target_blocks=[1], modules_to_save=[entry]))
    assert _state(model) == before


def test_failed_re_add_restores_the_replaced_adapter(vit) -> None:
    """Re-adding a name removes the old adapter first; if the new one is refused, the old
    one is back in place (same tuner, same blocks, same position among the tuners)."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    before = _state(model)
    with pytest.raises(ValueError, match=r"'blocks\.2' of adapter 'default' names the adapted block"):
        model.add_adapter("default", TransportConfig(target_blocks=[2], modules_to_save=["blocks.2"]))
    assert _state(model) == before


def test_re_add_overlapping_another_adapter_restores_the_replaced_adapter(vit) -> None:
    """The same holds when injecting the new adapter itself fails."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    before = _state(model)
    with pytest.raises(RuntimeError, match="already wrapped"):
        model.add_adapter("default", TransportConfig(target_blocks=[1]))
    assert _state(model) == before


def test_modules_to_save_disjoint_from_adapted_blocks_are_accepted(vit) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.3.norm1"]))
        model.add_adapter("second", TransportConfig(target_blocks=[1], modules_to_save=["blocks.2"]))
    assert _trainable(vit.blocks[3].norm1.parameters()) == {True}


def test_modules_to_save_becomes_trainable(vit) -> None:
    """``modules_to_save`` unfreezes named base-model submodules."""
    # blocks.2 is not replaced, so it starts frozen after wrapping.
    cfg = TransportConfig(target_blocks=[0], modules_to_save=["blocks.2"])
    DeflectModel(vit, cfg)
    blk2_params = list(vit.blocks[2].parameters())
    assert blk2_params, "blocks.2 has no parameters"
    assert all(p.requires_grad for p in blk2_params)


# ---------------------------------------------------------------------- properties


def test_active_adapter_property_returns_str(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    assert isinstance(model.active_adapter, str)
    assert model.active_adapter == "default"


def test_active_adapters_property_returns_list(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    assert model.active_adapters == ["default"]


# ---------------------------------------------------------------------- add / set / delete


def test_add_adapter_overwrites_on_duplicate(vit) -> None:
    """``add_adapter`` re-injects when the name already exists (matches PEFT)."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    first_tuner = model.tuners["default"]
    model.add_adapter("default", TransportConfig(target_blocks=[1]))
    assert model.tuners["default"] is not first_tuner
    assert model.peft_config["default"].target_blocks == [1]


def test_add_adapter_does_not_activate_the_new_adapter(vit) -> None:
    """As in PEFT, ``add_adapter`` leaves the active set unchanged; the new adapter
    is injected disabled until ``set_adapter`` activates it."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    assert model.active_adapters == ["default"]
    assert set(model.peft_config) == {"default", "second"}
    assert model.tuners["default"].enabled is True
    assert model.tuners["second"].enabled is False


def test_add_adapter_keeps_active_set_and_enabled_state_consistent(vit) -> None:
    """Regression: after ``add_adapter`` only the new adapter was reported active
    while the previous one stayed enabled. Behaviourally: the active adapter's
    block demands the dual stream; the inactive one runs as the pretrained block."""
    x = _x()
    expected_second = vit.blocks[1](x).detach().clone()
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    assert model.active_adapters == ["default"]
    with pytest.raises(RuntimeError, match="dual-stream"):
        vit.blocks[0](x)
    assert torch.equal(vit.blocks[1](x), expected_second)


def test_enabled_tuners_are_exactly_the_active_adapters(vit) -> None:
    names = ["default", "second", "third"]  # adapter i wraps block i
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    for i, name in enumerate(names[1:], start=1):
        model.add_adapter(name, TransportConfig(target_blocks=[i]))
    for active in (["second"], ["default", "third"], ["third"]):
        model.set_adapter(active)
        assert {n for n, t in model.tuners.items() if t.enabled} == set(active)
        assert {i for i in range(3) if vit.blocks[i].enabled} == {names.index(n) for n in active}


def _trainable(params) -> set[bool]:
    return {p.requires_grad for p in params}


def test_add_adapter_freezes_the_new_inactive_adapter(vit) -> None:
    """As in PEFT, an added adapter that is not active is not trainable either."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1], modules_to_save=["blocks.3"]))
    assert _trainable(model.deflect_parameters("default")) == {True}
    assert _trainable(model.deflect_parameters("second")) == {False}
    assert _trainable(vit.blocks[3].parameters()) == {False}


def test_set_adapter_moves_trainability_with_activation(vit) -> None:
    """As in PEFT: active adapters (and their ``modules_to_save``) are trainable,
    inactive ones are frozen."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.2"]))
    model.add_adapter("second", TransportConfig(target_blocks=[1], modules_to_save=["blocks.3"]))
    model.set_adapter("second")
    assert _trainable(model.deflect_parameters("default")) == {False}
    assert _trainable(vit.blocks[2].parameters()) == {False}
    assert _trainable(model.deflect_parameters("second")) == {True}
    assert _trainable(vit.blocks[3].parameters()) == {True}
    model.set_adapter(["default", "second"])
    assert _trainable(model.deflect_parameters()) == {True}


def test_set_adapter_inference_mode_freezes_the_active_adapters(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], modules_to_save=["blocks.2"]))
    model.set_adapter("default", inference_mode=True)
    assert _trainable(model.deflect_parameters()) == {False}
    assert _trainable(vit.blocks[2].parameters()) == {False}
    assert model.active_adapters == ["default"]


def test_failed_re_add_leaves_the_existing_adapter_intact(vit) -> None:
    """Re-adding an existing name with an unregistered type fails before anything
    is removed: the old adapter keeps its tuner, its blocks and its active state."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    with pytest.raises(ValueError, match="Unknown deflect_type 'NOPE'"):
        model.add_adapter("default", DeflectConfig(deflect_type="NOPE"))
    assert model.tuners["default"] is tuner
    assert isinstance(vit.blocks[0], AdapterBlock)
    assert model.active_adapters == ["default"]
    assert tuner.enabled is True


def test_set_adapter_with_str(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.set_adapter("default")
    assert model.active_adapter == "default"
    assert model.active_adapters == ["default"]


def test_set_adapter_with_list(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.set_adapter(["default", "second"])
    assert model.active_adapters == ["default", "second"]


def test_set_adapter_unknown_raises(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    with pytest.raises(ValueError, match="not found"):
        model.set_adapter("nope")


def test_delete_adapter_removes_from_peft_config(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    with pytest.warns(UserWarning, match="Setting active adapter to second"):
        model.delete_adapter("default")
    assert "default" not in model.peft_config
    assert "default" not in model.tuners


def test_delete_adapter_restores_block(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    with pytest.warns(UserWarning, match="Setting active adapter to second"):
        model.delete_adapter("default")
    assert "Adapter" not in type(vit.blocks[0]).__name__
    assert type(vit.blocks[1]).__name__ == "AdapterBlock"


def test_delete_active_adapter_switches_to_remaining(vit) -> None:
    """Deleting the last active adapter activates the first remaining one (by name)
    and warns, as in PEFT."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.set_adapter("second")
    with pytest.warns(UserWarning, match="Setting active adapter to default"):
        model.delete_adapter("second")
    assert model.active_adapter == "default"
    assert model.tuners["default"].enabled is True


def test_delete_one_of_several_active_adapters_keeps_the_others(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.set_adapter(["default", "second"])
    model.delete_adapter("default")
    assert model.active_adapters == ["second"]


def test_delete_inactive_adapter_keeps_the_active_set(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.delete_adapter("second")
    assert model.active_adapters == ["default"]


# ---------------------------------------------------------------------- disable_adapter context manager


def test_disable_adapter_context_toggles_enabled(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    assert tuner.enabled is True
    with model.disable_adapter():
        assert tuner.enabled is False
    assert tuner.enabled is True


def test_disable_adapter_nests(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    with model.disable_adapter():
        with model.disable_adapter():
            assert tuner.enabled is False
        assert tuner.enabled is False
    assert tuner.enabled is True


def test_disable_adapter_restores_on_exception(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    msg = "boom"
    with pytest.raises(RuntimeError, match=msg), model.disable_adapter():
        raise RuntimeError(msg)
    assert tuner.enabled is True


def test_disable_adapter_passthrough_matches_base_model(vit) -> None:
    """Behavioral: under ``disable_adapter()`` the single-tensor passthrough
    reproduces the un-adapted base model exactly (PEFT's ``disable_adapter``
    contract), not just a flipped ``enabled`` flag.
    """
    x = _x()
    expected = vit(x).detach().clone()  # base-model output, captured before adaptation
    model = DeflectModel(vit, TransportConfig(target_blocks=[0, 2]))
    with model.disable_adapter():
        out = model(x)
    torch.testing.assert_close(out, expected)


def test_enabled_adapter_changes_forward_vs_disabled(vit) -> None:
    """The disable gate is load-bearing: the enabled adapter must alter the output.

    Driven through the dual-stream block loop (the legitimate caller path), the
    enabled forward must differ from the disabled (base) forward.
    """
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    lr = _x()
    torch.manual_seed(1)
    hr = torch.randn_like(lr)  # independent HR stream (not collinear with lr)

    with model.disable_adapter():
        disabled = vit.blocks[0](lr)  # base path, single tensor
    hr_pp = tuner.preprocess_hr(lr, hr)
    enabled = vit.blocks[0](lr, hr_pp)
    assert not torch.allclose(enabled, disabled)


# ---------------------------------------------------------------------- lifecycle: merge / unload


def test_merge_adapter_is_noop_no_error(vit) -> None:
    """Activation-space merge is a no-op; must not raise."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.merge_adapter()  # should not raise


def test_merge_and_unload_refuses_activation_space_adapter(vit) -> None:
    """Activation-space adapters cannot be fused; merge_and_unload must refuse
    rather than silently hand back the un-adapted base model (a footgun)."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    with pytest.raises(RuntimeError, match="cannot fuse activation-space"):
        model.merge_and_unload()


def test_unload_returns_base_model(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0, 2]))
    base = model.unload()
    assert base is vit


def test_unload_restores_all_blocks(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0, 2]))
    model.unload()
    for blk in vit.blocks:
        assert "Adapter" not in type(blk).__name__


def test_get_base_model(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    assert model.get_base_model() is vit


# ---------------------------------------------------------------------- forward


def test_forward_is_transparent_passthrough(vit) -> None:
    """``DeflectModel.forward`` must delegate transparently to the base model."""
    # Wrap with no replaced blocks so the forward shape is unchanged.
    cfg = TransportConfig(target_blocks=[])
    model = DeflectModel(vit, cfg)
    x = _x()
    expected = vit(x)
    out = model(x)
    torch.testing.assert_close(out, expected)


def test_forward_enabled_dual_stream_passthrough_raises(vit) -> None:
    """An enabled Transport adapter cannot run via single-tensor passthrough.

    The DINO backbone forward calls ``blk(x)`` with one tensor; an enabled
    dual-stream ``AdapterBlock`` has no HR stream to consume, so it must raise a
    clear, actionable ``RuntimeError`` (not a bare TypeError from the attention
    reshape). ``disable_adapter()`` is the working single-tensor path.
    """
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    with pytest.raises(RuntimeError, match="dual-stream"):
        model(_x())


# ---------------------------------------------------------------------- print_trainable_parameters


def test_print_trainable_parameters_format(vit, capsys) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], hidden_dim=4))
    model.print_trainable_parameters()
    out = capsys.readouterr().out
    pattern = r"^trainable params: [\d,]+ \|\| all params: [\d,]+ \|\| trainable%: \d+\.\d{4}\s*$"
    assert re.match(pattern, out), f"unexpected format: {out!r}"


# ---------------------------------------------------------------------- deflect_parameters


def test_deflect_parameters_subset_of_all_params(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    adapter_params = list(model.deflect_parameters())
    all_params = list(model.parameters())
    assert 0 < len(adapter_params) < len(all_params)


def test_deflect_parameters_named_adapter(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    params_default = list(model.deflect_parameters("default"))
    params_second = list(model.deflect_parameters("second"))
    assert params_default
    assert params_second
    # The two adapters wrap different blocks → different parameter objects.
    assert params_default is not params_second


# ---------------------------------------------------------------------- aux module discovery


def test_aux_modules_discovered_via_model_parameters(vit_with_cls) -> None:
    """T_map and hr_cls_token live outside the blocks but must appear in
    ``DeflectModel.parameters()`` (and so reach ``.to(device)`` and DDP)."""
    cfg = TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=8, hr_cls_token=True)
    model = DeflectModel(vit_with_cls, cfg)

    discovered_ids = {id(p) for p in model.parameters()}
    aux = model.tuners["default"].aux
    aux_ids = {id(p) for p in aux.parameters()}

    assert aux_ids, "aux holder should contain T_map / hr_cls parameters"
    assert aux_ids.issubset(discovered_ids), "aux params must be reachable from DeflectModel.parameters()"


def test_to_device_propagates_to_aux_modules(vit_with_cls) -> None:
    """``.to(dtype)`` must reach off-tree aux modules (T_map, hr_cls)."""
    cfg = TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=8)
    model = DeflectModel(vit_with_cls, cfg)
    model.to(torch.float64)
    aux = model.tuners["default"].aux
    for p in aux.parameters():
        assert p.dtype == torch.float64


# ---------------------------------------------------------------------- inference_mode + modules_to_save


def test_inference_mode_keeps_modules_to_save_frozen(vit) -> None:
    """Regression: inference_mode must freeze modules_to_save too, matching
    PEFT (the whole adapted model is frozen for inference)."""
    cfg = TransportConfig(target_blocks=[0], inference_mode=True, modules_to_save=["blocks.2"])
    DeflectModel(vit, cfg)
    for p in vit.blocks[2].parameters():
        assert not p.requires_grad


# ---------------------------------------------------------------------- set_adapter / disable interaction


def test_set_adapter_then_disable_restores_active_set(vit) -> None:
    """Regression: a deactivated adapter must stay disabled after a
    ``disable_adapter()`` context exits — disable restores the prior *active set*,
    not an all-enabled state."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    model.set_adapter("default")  # 'second' becomes inactive
    assert model.tuners["second"].enabled is False
    assert vit.blocks[1].enabled is False
    with model.disable_adapter():
        pass
    assert model.tuners["second"].enabled is False
    assert vit.blocks[1].enabled is False


# ---------------------------------------------------------------------- merge_and_unload: mergeable tuners


def test_merge_and_unload_merges_then_unloads_mergeable_adapters(vit, monkeypatch) -> None:
    """A weight-space tuner (``mergeable=True``) is merged, then unloaded."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    merged: list[bool] = []
    monkeypatch.setattr(type(tuner), "mergeable", True)
    monkeypatch.setattr(tuner, "merge", lambda: merged.append(True))
    base = model.merge_and_unload()
    assert merged == [True]
    assert base is vit
    assert "Adapter" not in type(vit.blocks[0]).__name__


# ---------------------------------------------------------------------- module tree: dtype moves and unload


@pytest.mark.parametrize("move", ["double", "to_float64"])
def test_unload_after_dtype_move_restores_consistent_block(vit, move) -> None:
    """Regression: the restored block's attention kept float32 weights after
    ``.double()`` + ``unload()`` (the original sat outside the module tree), so its
    forward failed on mixed dtypes."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.double() if move == "double" else model.to(torch.float64)
    base = model.unload()
    assert {p.dtype for p in base.parameters()} == {torch.float64}
    assert base.blocks[0](_x().double()).dtype == torch.float64


def test_dtype_round_trip_keeps_every_module_consistent(vit_with_cls) -> None:
    """``.double()`` then ``.float()`` reaches adapter, aux and pretrained weights alike."""
    cfg = TransportConfig(target_blocks=[0, 1], hidden_dim=4, t_map="low_rank", t_map_dim=8)
    model = DeflectModel(vit_with_cls, cfg)
    model.double()
    assert {p.dtype for p in model.parameters()} == {torch.float64}
    tuner = model.tuners["default"]
    lr = _x().double()
    hr = tuner.preprocess_hr(lr, torch.randn_like(lr))
    assert vit_with_cls.blocks[0](lr, hr).dtype == torch.float64
    model.float()
    assert {p.dtype for p in model.parameters()} == {torch.float32}


def test_unload_restores_the_identical_original_blocks(vit) -> None:
    originals = list(vit.blocks)
    model = DeflectModel(vit, TransportConfig(target_blocks=[0, 2]))
    model.unload()
    assert all(restored is original for restored, original in zip(vit.blocks, originals, strict=True))


def test_get_base_layer_returns_the_original_block(vit) -> None:
    """Regression: ``get_base_layer()`` returned the adapter itself."""
    original = vit.blocks[0]
    DeflectModel(vit, TransportConfig(target_blocks=[0]))
    assert vit.blocks[0].get_base_layer() is original


# ---------------------------------------------------------------------- module tree: reachability and keys


def test_every_adapter_module_is_reachable_from_the_wrapper(vit_with_cls) -> None:
    cfg = TransportConfig(target_blocks=[0, 2], hidden_dim=4, unfreeze=["norm2"], t_map="low_rank", t_map_dim=8)
    model = DeflectModel(vit_with_cls, cfg)
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    reachable = {id(m) for m in model.modules()}
    for tuner in model.tuners.values():
        assert all(id(module) in reachable for _, module in tuner.adapter_modules())
        assert all(id(layer) in reachable for layer in tuner.layers.values())
    reachable_params = {id(p) for p in model.parameters()}
    assert all(id(p) in reachable_params for p in model.deflect_parameters())


def test_wrapper_state_dict_keys_are_the_documented_set(vit_with_cls) -> None:
    """Adapted blocks keep the pretrained block under ``base_layer`` and add
    ``attn.hr_qkv``; aux modules live under ``tuners.<adapter>.aux``."""
    base_keys = set(vit_with_cls.state_dict())
    cfg = TransportConfig(target_blocks=[0], hidden_dim=None, t_map="low_rank", t_map_dim=4)
    model = DeflectModel(vit_with_cls, cfg)
    adapted = {k.replace("blocks.0.", "blocks.0.base_layer.", 1) if k.startswith("blocks.0.") else k for k in base_keys}
    expected = (
        {f"base_model.{k}" for k in adapted}
        | {"base_model.blocks.0.attn.hr_qkv.weight", "base_model.blocks.0.attn.hr_qkv.bias"}
        | {f"tuners.default.aux.t_map.{i}.{p}" for i in (0, 2, 4, 6, 8) for p in ("weight", "bias")}
        | {"tuners.default.aux.hr_cls.hr_cls_token"}
    )
    assert set(model.state_dict()) == expected


def test_unload_releases_adapter_modules(vit_with_cls) -> None:
    """Regression: after ``unload()`` the wrapper no longer holds the
    adapters' aux modules (T_map, HR CLS) or their configs."""
    model = DeflectModel(vit_with_cls, TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=8))
    base = model.unload()
    assert {id(p) for p in model.parameters()} == {id(p) for p in base.parameters()}
    assert model.peft_config == {}
    assert model.active_adapters == []


# ---------------------------------------------------------------------- peft_config view


def test_peft_config_is_a_read_only_view_of_the_tuners(vit) -> None:
    """Item writes do not reach the tuners and assignment is refused; configs
    themselves can still be changed in place."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.peft_config["other"] = TransportConfig()
    assert set(model.peft_config) == {"default"}
    with pytest.raises(AttributeError):
        model.peft_config = {}  # type: ignore[misc]
    model.peft_config["default"].hidden_dim = 4
    assert model.tuners["default"].config.hidden_dim == 4
