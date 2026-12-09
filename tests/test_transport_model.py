"""``TransportModel`` BaseTuner: inject, remove, share, target_blocks strategies.

Inspired by PEFT's ``tests/test_custom_models.py`` (target_modules resolution)
and ``tests/test_low_level_api.py`` (BaseTuner ``_inject``/``remove`` lifecycle).
"""

from __future__ import annotations

import pytest
import torch
from helpers import FakeViTWithCls, assemble_streams, drive_blocks
from torch import nn

from deflect import DeflectModel, TransportConfig
from deflect.tuners.transport.model import TransportModel, _layer_strategy

# ---------------------------------------------------------------------- _layer_strategy


def test_strategy_all() -> None:
    assert _layer_strategy("all", 12) == list(range(12))


def test_strategy_early_standard() -> None:
    assert _layer_strategy("early", 12) == [0, 1, 2]


def test_strategy_early_clamps_when_n_lt_3() -> None:
    assert _layer_strategy("early", 2) == [0, 1]


def test_strategy_early_single_block() -> None:
    assert _layer_strategy("early", 1) == [0]


def test_strategy_late_standard() -> None:
    assert _layer_strategy("late", 12) == [9, 10, 11]


def test_strategy_late_clamps_when_n_lt_3() -> None:
    assert _layer_strategy("late", 2) == [0, 1]


def test_strategy_middle_standard() -> None:
    # n=12, mid=6 → [5, 6, 7]
    assert _layer_strategy("middle", 12) == [5, 6, 7]


def test_strategy_middle_small_n() -> None:
    # n=3, mid=1 → [0, 1, 2]
    result = _layer_strategy("middle", 3)
    assert all(0 <= i < 3 for i in result)


def test_strategy_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown target_blocks"):
        _layer_strategy("bogus", 12)


# ---------------------------------------------------------------------- _inject: explicit indices


def test_inject_explicit_indices_replaces_only_those_blocks(deep_vit) -> None:
    DeflectModel(deep_vit, TransportConfig(target_blocks=[1, 3]))
    assert type(deep_vit.blocks[0]).__name__ != "AdapterBlock"
    assert type(deep_vit.blocks[1]).__name__ == "AdapterBlock"
    assert type(deep_vit.blocks[2]).__name__ != "AdapterBlock"
    assert type(deep_vit.blocks[3]).__name__ == "AdapterBlock"


def test_inject_with_strategy_keyword(deep_vit) -> None:
    # depth=8, "late" → [5, 6, 7]
    DeflectModel(deep_vit, TransportConfig(target_blocks="late"))
    for i in range(5):
        assert type(deep_vit.blocks[i]).__name__ != "AdapterBlock"
    for i in (5, 6, 7):
        assert type(deep_vit.blocks[i]).__name__ == "AdapterBlock"


def test_inject_none_targets_all_blocks(vit) -> None:
    DeflectModel(vit, TransportConfig(target_blocks=None))
    for blk in vit.blocks:
        assert type(blk).__name__ == "AdapterBlock"


def test_inject_empty_list_injects_nothing(vit) -> None:
    DeflectModel(vit, TransportConfig(target_blocks=[]))
    for blk in vit.blocks:
        assert type(blk).__name__ != "AdapterBlock"


def test_inject_via_layers_to_transform_fallback(vit) -> None:
    """When ``target_blocks`` is None, ``layers_to_transform`` is used as fallback."""
    cfg = TransportConfig(target_blocks=None, layers_to_transform=2)
    DeflectModel(vit, cfg)
    assert type(vit.blocks[2]).__name__ == "AdapterBlock"
    # Other blocks untouched.
    for i in (0, 1, 3):
        assert type(vit.blocks[i]).__name__ != "AdapterBlock"


def test_inject_layers_to_transform_list(vit) -> None:
    cfg = TransportConfig(target_blocks=None, layers_to_transform=[0, 3])
    DeflectModel(vit, cfg)
    assert type(vit.blocks[0]).__name__ == "AdapterBlock"
    assert type(vit.blocks[3]).__name__ == "AdapterBlock"
    assert type(vit.blocks[1]).__name__ != "AdapterBlock"


# ---------------------------------------------------------------------- rank_pattern


def test_rank_pattern_overrides_hidden_dim_per_block(deep_vit) -> None:
    """``rank_pattern={"1": 8}`` overrides ``hidden_dim`` for block 1 only."""
    cfg = TransportConfig(target_blocks=[0, 1], hidden_dim=4, rank_pattern={"1": 8})
    DeflectModel(deep_vit, cfg)
    blk0_attn = deep_vit.blocks[0].attn
    blk1_attn = deep_vit.blocks[1].attn
    # Block 0: hidden_dim=4 → Sequential(4→3*embed_dim)
    assert isinstance(blk0_attn.hr_qkv, nn.Sequential)
    assert blk0_attn.hr_qkv[0].out_features == 4
    # Block 1: rank_pattern overrides to 8.
    assert isinstance(blk1_attn.hr_qkv, nn.Sequential)
    assert blk1_attn.hr_qkv[0].out_features == 8


def test_rank_pattern_none_gives_full_rank(vit) -> None:
    """Without ``hidden_dim`` and without ``rank_pattern``, all blocks get full-rank QKV."""
    cfg = TransportConfig(target_blocks=[0], hidden_dim=None)
    DeflectModel(vit, cfg)
    assert isinstance(vit.blocks[0].attn.hr_qkv, nn.Linear)


# ---------------------------------------------------------------------- _share_hr_qkv


def test_shared_hr_qkv_same_object_across_blocks(deep_vit) -> None:
    cfg = TransportConfig(target_blocks=[0, 1, 2], shared=True)
    DeflectModel(deep_vit, cfg)
    first = deep_vit.blocks[0].attn.hr_qkv
    for idx in (1, 2):
        assert deep_vit.blocks[idx].attn.hr_qkv is first


def test_unshared_hr_qkv_different_objects(deep_vit) -> None:
    cfg = TransportConfig(target_blocks=[0, 1, 2], shared=False)
    DeflectModel(deep_vit, cfg)
    a = deep_vit.blocks[0].attn.hr_qkv
    b = deep_vit.blocks[1].attn.hr_qkv
    assert a is not b


def test_shared_single_block_no_error(vit) -> None:
    """``shared=True`` with a single target block is a no-op (guarded by ``len > 1``)."""
    cfg = TransportConfig(target_blocks=[0], shared=True)
    DeflectModel(vit, cfg)  # must not raise


def test_shared_low_rank_qkv_same_object(deep_vit) -> None:
    """Sharing must work for Sequential (low-rank) hr_qkv, not just Linear."""
    cfg = TransportConfig(target_blocks=[0, 1], shared=True, hidden_dim=4)
    DeflectModel(deep_vit, cfg)
    assert deep_vit.blocks[0].attn.hr_qkv is deep_vit.blocks[1].attn.hr_qkv


# ---------------------------------------------------------------------- T_map


def test_t_map_false_gives_identity(vit) -> None:
    cfg = TransportConfig(target_blocks=[0], t_map=False)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    assert isinstance(tuner.aux["t_map"], nn.Identity)


def test_t_map_low_rank_gives_sequential(vit) -> None:
    cfg = TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=32)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    t_map = tuner.aux["t_map"]
    assert isinstance(t_map, nn.Sequential)


def test_t_map_low_rank_depth(vit) -> None:
    """The low-rank T_map MLP must have the right number of layers (5 Linear + 4 ReLU = 9 children)."""
    cfg = TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=32)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    t_map = tuner.aux["t_map"]
    linears = [m for m in t_map if isinstance(m, nn.Linear)]
    assert len(linears) == 5


# ---------------------------------------------------------------------- hr_cls_token


def test_hr_cls_token_allocated_when_backbone_has_cls(vit_with_cls) -> None:
    cfg = TransportConfig(target_blocks=[0], hr_cls_token=True)
    model = DeflectModel(vit_with_cls, cfg)
    tuner = model.tuners["default"]
    param = tuner.hr_cls_token()
    assert param is not None
    assert isinstance(param, torch.nn.Parameter)


def test_hr_cls_token_initialized_from_backbone(vit_with_cls) -> None:
    """The HR CLS token must be initialized from ``backbone.cls_token.data``."""
    cfg = TransportConfig(target_blocks=[0], hr_cls_token=True)
    model = DeflectModel(vit_with_cls, cfg)
    tuner = model.tuners["default"]
    hr_cls = tuner.hr_cls_token()
    assert hr_cls is not None
    assert torch.equal(hr_cls.data, vit_with_cls.cls_token.data)


def test_hr_cls_token_none_when_disabled(vit_with_cls) -> None:
    cfg = TransportConfig(target_blocks=[0], hr_cls_token=False)
    model = DeflectModel(vit_with_cls, cfg)
    tuner = model.tuners["default"]
    assert tuner.hr_cls_token() is None


def test_hr_cls_token_none_when_backbone_lacks_cls(vit) -> None:
    """When the backbone has no ``cls_token``, the parameter is not allocated (even if ``hr_cls_token=True``)."""
    cfg = TransportConfig(target_blocks=[0], hr_cls_token=True)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    assert tuner.hr_cls_token() is None


# ---------------------------------------------------------------------- preprocess_hr


def test_preprocess_hr_matches_lr_norm(vit) -> None:
    """After ``preprocess_hr`` (Identity T_map), each token's HR norm equals the LR norm."""
    cfg = TransportConfig(target_blocks=[0], t_map=False)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]

    torch.manual_seed(0)
    lr = torch.randn(2, 5, 16)
    hr = torch.randn(2, 5, 16) * 10.0  # deliberately different scale

    hr_out = tuner.preprocess_hr(lr, hr)
    hr_norms = torch.linalg.norm(hr_out, dim=-1)
    lr_norms = torch.linalg.norm(lr, dim=-1)
    torch.testing.assert_close(hr_norms, lr_norms)


def test_preprocess_hr_raises_on_nan(vit) -> None:
    cfg = TransportConfig(target_blocks=[0], t_map=False)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]

    lr = torch.randn(2, 5, 16)
    hr = torch.full((2, 5, 16), float("nan"))
    with pytest.raises(ValueError, match="NaN"):
        tuner.preprocess_hr(lr, hr)


# ---------------------------------------------------------------------- remove


def test_remove_restores_original_blocks(deep_vit) -> None:
    originals = {1: deep_vit.blocks[1], 3: deep_vit.blocks[3]}
    model = DeflectModel(deep_vit, TransportConfig(target_blocks=[1, 3]))
    model.tuners["default"].remove(deep_vit)
    for idx, original in originals.items():
        assert deep_vit.blocks[idx] is original


def test_remove_clears_layer_index(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    assert list(tuner.layers) == ["blocks.0"]
    tuner.remove(vit)
    assert not tuner.layers


def test_layers_are_indexed_by_path_in_the_base_model(detector) -> None:
    model = DeflectModel(detector, TransportConfig(target_blocks=[0, 2]))
    tuner = model.tuners["default"]
    assert list(tuner.layers) == ["backbone.blocks.0", "backbone.blocks.2"]
    assert all(detector.get_submodule(path) is layer for path, layer in tuner.layers.items())


# ---------------------------------------------------------------------- backbone resolution


def test_resolves_via_model_blocks(vit) -> None:
    DeflectModel(vit, TransportConfig(target_blocks=[0]))  # vit.blocks present — must not raise


def test_resolves_via_backbone_blocks(detector) -> None:
    DeflectModel(detector, TransportConfig(target_blocks=[0]))
    assert type(detector.backbone.blocks[0]).__name__ == "AdapterBlock"


def test_missing_backbone_raises_attribute_error() -> None:
    naked = nn.Linear(8, 8)
    with pytest.raises(AttributeError, match="DINO-style ViT"):
        DeflectModel(naked, TransportConfig(target_blocks=[0]))


# ---------------------------------------------------------------------- overlapping adapters


def test_overlapping_transport_adapter_raises(vit) -> None:
    """A second Transport adapter over an already-adapted block raises a clear
    RuntimeError instead of a confusing ``'UntangledAttention' has no 'qkv'``."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    with pytest.raises(RuntimeError, match="already wrapped"):
        model.add_adapter("second", TransportConfig(target_blocks=[0]))


def test_disjoint_second_adapter_ok(vit) -> None:
    """Non-overlapping second adapter is still supported."""
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))  # must not raise
    assert type(vit.blocks[0]).__name__ == "AdapterBlock"
    assert type(vit.blocks[1]).__name__ == "AdapterBlock"


# ---------------------------------------------------------------------- documented caller loop
#
# deflect deliberately leaves stream assembly to the caller (README + CLAUDE.md
# invariant: "callers must invoke preprocess_hr ... and prepend hr_cls_token ...
# before driving the dual-stream block loop"). These tests exercise that
# *documented* pattern end-to-end through the real library building blocks
# (``helpers.assemble_streams`` / ``drive_blocks``), without adding a library method
# that re-bundles the intentionally-split assembly.


def test_documented_caller_loop_with_cls(vit_with_cls) -> None:
    model = DeflectModel(vit_with_cls, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    torch.manual_seed(0)
    lr, hr, pos = torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(1, 6, 16)
    lr_s, hr_s = assemble_streams(vit_with_cls, tuner, lr, hr, pos)
    assert lr_s.shape == hr_s.shape == (2, 6, 16)


def test_documented_caller_loop_no_cls_backbone_keeps_length(vit) -> None:
    model = DeflectModel(vit, TransportConfig(target_blocks=[0]))
    tuner = model.tuners["default"]
    lr, hr, pos = torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(1, 6, 16)
    lr_s, hr_s = assemble_streams(vit, tuner, lr, hr, pos)
    assert lr_s.shape == hr_s.shape == (2, 5, 16)


def test_documented_caller_loop_hr_cls_disabled_does_not_crash(vit_with_cls) -> None:
    """Regression: the documented loop with hr_cls_token=False must stay
    length-aligned (frozen fallback) and run end-to-end, not crash on ``None.expand``."""
    cfg = TransportConfig(target_blocks=[0, 1, 2, 3], hr_cls_token=False)
    model = DeflectModel(vit_with_cls, cfg)
    tuner = model.tuners["default"]
    torch.manual_seed(0)
    lr, hr, pos = torch.randn(2, 5, 16), torch.randn(2, 5, 16), torch.randn(1, 6, 16)
    lr_s, hr_s = assemble_streams(vit_with_cls, tuner, lr, hr, pos)
    assert lr_s.shape == hr_s.shape == (2, 6, 16)
    assert drive_blocks(vit_with_cls, lr_s, hr_s).shape == (2, 6, 16)


def test_documented_caller_loop_differs_from_disabled(vit_with_cls) -> None:
    """The documented loop runs end-to-end and differs from the disabled path."""
    model = DeflectModel(vit_with_cls, TransportConfig(target_blocks=[0, 1, 2, 3]))
    tuner = model.tuners["default"]
    torch.manual_seed(0)
    lr = torch.randn(2, 5, 16)
    torch.manual_seed(1)
    hr = torch.randn(2, 5, 16)
    pos = torch.randn(1, 6, 16)
    lr_s, hr_s = assemble_streams(vit_with_cls, tuner, lr, hr, pos)

    enabled = drive_blocks(vit_with_cls, lr_s, hr_s)
    with model.disable_adapter():
        disabled = lr_s
        for blk in vit_with_cls.blocks:
            disabled = blk(disabled)
    assert not torch.allclose(enabled, disabled)


# Keep explicit import alive.
_ = TransportModel


# ---------------------------------------------------------------------- head count resolution


def test_num_heads_falls_back_to_model_level(vit) -> None:
    """Without ``block.attn.num_heads`` the model-level ``num_heads`` is used."""
    del vit.blocks[0].attn.num_heads
    DeflectModel(vit, TransportConfig(target_blocks=[0]))
    assert vit.blocks[0].attn.num_heads == vit.num_heads


def test_num_heads_missing_everywhere_raises(vit) -> None:
    del vit.blocks[0].attn.num_heads
    del vit.num_heads
    with pytest.raises(AttributeError, match="attention head count"):
        DeflectModel(vit, TransportConfig(target_blocks=[0]))


# ---------------------------------------------------------------------- adapter dtype


@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_adapter_weights_are_upcast_to_fp32_on_half_precision_backbones(half) -> None:
    """As PEFT's default ``autocast_adapter_dtype=True``: adapter-owned weights of a
    float16/bfloat16 backbone are created in float32; the backbone keeps its dtype."""
    vit = FakeViTWithCls().to(half)
    cfg = TransportConfig(target_blocks=[0, 1], hidden_dim=4, unfreeze=["norm2"], t_map="low_rank", t_map_dim=8)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    owned = [*vit.blocks[0].attn.parameters(), *vit.blocks[1].attn.parameters(), *tuner.aux.parameters()]
    assert {p.dtype for p in owned} == {torch.float32}
    assert {p.dtype for p in vit.blocks[0].base_layer.parameters()} == {half}  # incl. unfrozen norm2


def test_adapter_weights_keep_float64() -> None:
    """Only half-precision dtypes are upcast (as in PEFT); a float64 backbone gets float64 adapters."""
    vit = FakeViTWithCls().double()
    model = DeflectModel(vit, TransportConfig(target_blocks=[0], t_map="low_rank", t_map_dim=8))
    owned = [*vit.blocks[0].attn.parameters(), *model.tuners["default"].aux.parameters()]
    assert {p.dtype for p in owned} == {torch.float64}


@pytest.mark.parametrize("hr_cls_token", [True, False])
@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("half", [torch.float16, torch.bfloat16])
def test_half_precision_backbone_runs_the_dual_stream_loop(half, autocast, hr_cls_token) -> None:
    """With float32 adapter weights in a half-precision backbone the forward stays
    dtype-consistent, as PEFT's layers do (adapter input cast to the adapter dtype,
    adapter output cast back to the base dtype): the loop runs eagerly and under
    CPU autocast, returns the backbone dtype, and trains the float32 adapter."""
    torch.manual_seed(0)
    vit = FakeViTWithCls().to(half)
    cfg = TransportConfig(target_blocks=[0, 1], hidden_dim=4, t_map="low_rank", t_map_dim=8, hr_cls_token=hr_cls_token)
    model = DeflectModel(vit, cfg)
    tuner = model.tuners["default"]
    lr, hr, pos = (
        torch.randn(2, 5, 16, dtype=half),
        torch.randn(2, 5, 16, dtype=half),
        torch.randn(1, 6, 16, dtype=half),
    )
    with torch.autocast("cpu", dtype=half, enabled=autocast):
        out = drive_blocks(vit, *assemble_streams(vit, tuner, lr, hr, pos))
    assert out.dtype == half
    assert torch.isfinite(out).all()
    out.float().sum().backward()
    adapter_params = list(model.deflect_parameters())
    assert {p.dtype for p in adapter_params} == {torch.float32}
    assert all(p.grad is not None for p in adapter_params)
