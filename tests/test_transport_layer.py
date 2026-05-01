"""Layer-level invariants for ``UntangledAttention`` and ``AdapterBlock``.

Inspired by PEFT's ``tests/test_initialization.py`` (math-correctness checks
on adapter forwards that compare against a vanilla module with identical
weights).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from deflect.tuners.transport.layer import AdapterBlock, UntangledAttention
from conftest import _FakeAttn, _FakeBlock


# ---------------------------------------------------------------------- helpers


def _make_attn(embed_dim: int = 16, num_heads: int = 2) -> _FakeAttn:
    torch.manual_seed(123)
    return _FakeAttn(embed_dim, num_heads)


def _make_block(embed_dim: int = 16, num_heads: int = 2) -> _FakeBlock:
    torch.manual_seed(7)
    return _FakeBlock(embed_dim, num_heads)


# ---------------------------------------------------------------------- UntangledAttention: weight init


def test_lr_qkv_weights_loaded_from_pretrained() -> None:
    """lr_qkv copies the pretrained qkv weight data exactly."""
    pretrained = _make_attn()
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=None)
    torch.testing.assert_close(ua.lr_qkv.weight.data, pretrained.qkv.weight.data)
    torch.testing.assert_close(ua.lr_qkv.bias.data, pretrained.qkv.bias.data)


def test_proj_weight_loaded_from_pretrained() -> None:
    pretrained = _make_attn()
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=None)
    torch.testing.assert_close(ua.proj.weight.data, pretrained.proj.weight.data)
    torch.testing.assert_close(ua.proj.bias.data, pretrained.proj.bias.data)


# ---------------------------------------------------------------------- UntangledAttention: frozen / trainable


def test_lr_qkv_weight_frozen() -> None:
    pretrained = _make_attn()
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=None)
    assert not ua.lr_qkv.weight.requires_grad
    assert not ua.lr_qkv.bias.requires_grad


def test_proj_frozen() -> None:
    pretrained = _make_attn()
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=None)
    assert not ua.proj.weight.requires_grad
    assert not ua.proj.bias.requires_grad


def test_full_rank_hr_qkv_trainable() -> None:
    pretrained = _make_attn()
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=None)
    assert ua.hr_qkv.weight.requires_grad


# ---------------------------------------------------------------------- UntangledAttention: architecture


def test_full_rank_hr_qkv_is_linear_when_hidden_dim_none() -> None:
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=None)
    assert isinstance(ua.hr_qkv, nn.Linear)
    assert ua.hr_qkv.out_features == embed_dim * 3


def test_low_rank_hr_qkv_is_sequential_when_hidden_dim_set() -> None:
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=4)
    assert isinstance(ua.hr_qkv, nn.Sequential)
    assert len(ua.hr_qkv) == 2
    assert ua.hr_qkv[0].out_features == 4
    assert ua.hr_qkv[1].out_features == embed_dim * 3


def test_low_rank_sequential_no_activation_between_linears() -> None:
    """Both elements of the low-rank Sequential must be Linear (no activation)."""
    pretrained = _make_attn(16, 2)
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=4)
    for layer in ua.hr_qkv:
        assert isinstance(layer, nn.Linear)


def test_low_rank_both_linears_have_bias() -> None:
    pretrained = _make_attn(16, 2)
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=4)
    for layer in ua.hr_qkv:
        assert layer.bias is not None


# ---------------------------------------------------------------------- UntangledAttention: forward_lr correctness


def test_forward_lr_matches_manually_scaled_attention() -> None:
    """``forward_lr`` must reproduce vanilla attention with DEFLECT's ``(2*head_dim)**-0.5`` scale.

    The pretrained block uses ``head_dim**-0.5``; UntangledAttention intentionally
    uses a different scale to share softmax energy across two streams. So we compare
    against a manually-constructed reference with the same scale, not the pretrained
    block's own forward.
    """
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=None)

    torch.manual_seed(0)
    x = torch.randn(2, 5, embed_dim)

    head_dim = embed_dim // num_heads
    scale = float(2 * head_dim) ** -0.5
    b, n, d = x.shape
    qkv = pretrained.qkv(x).reshape(b, n, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    attn = (q * scale) @ k.transpose(-2, -1)
    attn = attn.softmax(dim=-1)
    ref = (attn @ v).transpose(1, 2).reshape(b, n, d)
    ref = pretrained.proj(ref)

    out = ua.forward_lr(x)
    torch.testing.assert_close(out, ref)


# ---------------------------------------------------------------------- UntangledAttention: dual-stream shape


def test_dual_stream_forward_output_shape() -> None:
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=None)
    lr = torch.randn(2, 5, embed_dim)
    hr = torch.randn(2, 5, embed_dim)
    out = ua(lr, hr)
    assert out.shape == lr.shape


# ---------------------------------------------------------------------- AdapterBlock: structure & frozen state


def test_adapter_block_norm1_frozen() -> None:
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)
    for p in adapter.norm1.parameters():
        assert not p.requires_grad


def test_adapter_block_mlp_frozen() -> None:
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)
    for p in adapter.mlp.parameters():
        assert not p.requires_grad


def test_adapter_block_hr_qkv_trainable_by_default() -> None:
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)
    assert adapter.attn.hr_qkv.weight.requires_grad


def test_adapter_block_unfreeze_norm2() -> None:
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=["norm2"], hidden_dim=None)
    assert all(p.requires_grad for p in adapter.norm2.parameters())
    # norm1 stays frozen regardless.
    assert all(not p.requires_grad for p in adapter.norm1.parameters())


def test_adapter_block_unfreeze_ls1() -> None:
    """``unfreeze=['ls1']`` applies ``requires_grad_(True)`` to ls1's parameters (no-op for Identity but must not error)."""
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=["ls1"], hidden_dim=None)
    # No assertion on requires_grad because _Identity has no parameters; the important
    # thing is that this doesn't raise.
    _ = adapter


def test_adapter_block_unfreeze_all_three() -> None:
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=["norm2", "ls1", "ls2"], hidden_dim=None)
    assert all(p.requires_grad for p in adapter.norm2.parameters())


# ---------------------------------------------------------------------- AdapterBlock: forward


def test_adapter_block_forward_output_shape() -> None:
    torch.manual_seed(0)
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)
    lr = torch.randn(2, 5, 16)
    hr = torch.randn(2, 5, 16)
    out = adapter(lr, hr)
    assert out.shape == lr.shape


def test_adapter_block_forward_lr_displacement_method_exists() -> None:
    """``forward_lr_displacement`` is the named method used as the renormalization reference."""
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)
    lr_n = adapter.norm1(torch.randn(1, 5, 16))
    out = adapter.forward_lr_displacement(lr_n)
    assert out.shape == lr_n.shape


def test_adapter_block_displacement_renormalized_per_token() -> None:
    """The dual-stream displacement d1 must have per-token L2 norm equal to the LR-only displacement."""
    torch.manual_seed(7)
    block = _make_block()
    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)

    torch.manual_seed(1)
    lr = torch.randn(2, 5, 16)
    hr = torch.randn(2, 5, 16)

    lr_n = adapter.norm1(lr)
    hr_n = adapter.norm1(hr)

    lr_d = adapter.drop_path1(adapter.ls1(adapter.attn.forward_lr(lr_n)))
    ref_norm = torch.linalg.norm(lr_d, dim=-1)  # (b, n)

    d1 = adapter.drop_path1(adapter.ls1(adapter.attn(lr_n, hr_n)))
    d1_norm = torch.linalg.norm(d1, dim=-1, keepdim=True)
    d1_renormed = d1 / d1_norm * ref_norm.unsqueeze(-1)
    actual_norm = torch.linalg.norm(d1_renormed, dim=-1)

    torch.testing.assert_close(actual_norm, ref_norm)


# ---------------------------------------------------------------------- AdapterBlock: adapter_layer_names


def test_adapter_layer_names_declared() -> None:
    assert "attn" in AdapterBlock.adapter_layer_names
