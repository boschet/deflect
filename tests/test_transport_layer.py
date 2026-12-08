"""Layer-level invariants for ``UntangledAttention`` and ``AdapterBlock``.

Inspired by PEFT's ``tests/test_initialization.py`` (math-correctness checks
on adapter forwards that compare against a vanilla module with identical
weights).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from deflect.tuners.transport.layer import AdapterBlock, UntangledAttention
from conftest import _FakeAttn, _FakeBlock


# ---------------------------------------------------------------------- helpers


def _make_attn(embed_dim: int = 16, num_heads: int = 2) -> _FakeAttn:
    torch.manual_seed(123)
    return _FakeAttn(embed_dim, num_heads)


def _make_block(embed_dim: int = 16, num_heads: int = 2) -> _FakeBlock:
    torch.manual_seed(7)
    return _FakeBlock(embed_dim, num_heads)


# Generic multi-head reshape helpers, used to build *independent* attention
# references (via ``torch.nn.functional.scaled_dot_product_attention``) for the
# math-correctness tests below — standard tensor ops, no DEFLECT-specific logic.


def _split_heads(t: torch.Tensor, num_heads: int) -> torch.Tensor:
    """(batch, tokens, embed) -> (batch, heads, tokens, head_dim)."""
    head_dim = t.shape[-1] // num_heads
    return t.unflatten(-1, (num_heads, head_dim)).transpose(1, 2)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    """(batch, heads, tokens, head_dim) -> (batch, tokens, embed)."""
    return t.transpose(1, 2).flatten(2)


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


def test_forward_lr_is_standard_attention_at_two_stream_scale() -> None:
    """``forward_lr`` is standard scaled-dot-product attention over the frozen LR
    projection, at DEFLECT's two-stream temperature ``(2*head_dim)**-0.5`` (Eq. 10).

    The reference is built from the pretrained module plus torch's own
    ``scaled_dot_product_attention`` — an independent attention oracle, not a
    hand-rolled softmax. The two-stream scale (not the block's ``head_dim**-0.5``)
    is the renormalization reference for the deflection (Eq. 12).
    """
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=None)

    torch.manual_seed(0)
    x = torch.randn(2, 5, embed_dim)

    q, k, v = (_split_heads(t, num_heads) for t in pretrained.qkv(x).chunk(3, dim=-1))
    scale = float(2 * (embed_dim // num_heads)) ** -0.5
    attended = F.scaled_dot_product_attention(q, k, v, scale=scale)
    ref = pretrained.proj(_merge_heads(attended))

    torch.testing.assert_close(ua.forward_lr(x), ref)


# ---------------------------------------------------------------------- UntangledAttention: dual-stream math


def test_dual_stream_forward_output_shape() -> None:
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=None)
    lr = torch.randn(2, 5, embed_dim)
    hr = torch.randn(2, 5, embed_dim)
    out = ua(lr, hr)
    assert out.shape == lr.shape


def test_dual_stream_attention_uses_summed_projections() -> None:
    """Untangled attention (Eqs. 9-10): scores come from the *summed* LR+HR query
    and key projections, attending over the *summed* LR+HR value projection.

    Reference is built by summing the two streams' projections and feeding torch's
    ``scaled_dot_product_attention`` — so this pins the four RGB/spectral cross
    terms (the algebraic expansion of the summed dot product), the value sum, and
    the two-stream scale, against an independent attention oracle.
    """
    embed_dim, num_heads = 16, 2
    pretrained = _make_attn(embed_dim, num_heads)
    ua = UntangledAttention(pretrained, num_heads=num_heads, hidden_dim=None)

    torch.manual_seed(0)
    lr = torch.randn(2, 5, embed_dim)
    hr = torch.randn(2, 5, embed_dim)

    lr_q, lr_k, lr_v = (_split_heads(t, num_heads) for t in ua.lr_qkv(lr).chunk(3, dim=-1))
    hr_q, hr_k, hr_v = (_split_heads(t, num_heads) for t in ua.hr_qkv(hr).chunk(3, dim=-1))
    scale = float(2 * (embed_dim // num_heads)) ** -0.5
    attended = F.scaled_dot_product_attention(lr_q + hr_q, lr_k + hr_k, lr_v + hr_v, scale=scale)
    ref = ua.proj(_merge_heads(attended))

    torch.testing.assert_close(ua(lr, hr), ref)


def test_dual_stream_differs_from_single_stream() -> None:
    """The HR stream genuinely changes the attention output (it is not ignored)."""
    embed_dim, num_heads = 16, 2
    ua = UntangledAttention(_make_attn(embed_dim, num_heads), num_heads=num_heads, hidden_dim=None)
    torch.manual_seed(0)
    lr = torch.randn(2, 5, embed_dim)
    hr = torch.randn(2, 5, embed_dim)
    assert not torch.allclose(ua(lr, hr), ua.forward_lr(lr))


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


def test_forward_displacement_matches_lr_norm_per_token() -> None:
    """Deflection constraint (Eq. 12): on the real ``forward_displacement`` path,
    the deflected displacement's per-token L2 norm equals the unmodified (LR-only)
    displacement's per-token norm.

    Asserted directly on the methods the block's ``forward`` uses, so it pins the
    actual code path rather than a reconstruction of the renormalization.
    """
    torch.manual_seed(7)
    adapter = AdapterBlock(_make_block(), num_heads=2, unfreeze=[], hidden_dim=None)

    torch.manual_seed(1)
    lr_n = adapter.norm1(torch.randn(2, 5, 16))
    hr_n = adapter.norm1(torch.randn(2, 5, 16))

    reference = adapter.forward_lr_displacement(lr_n)
    deflected = adapter.forward_displacement(lr_n, hr_n)

    torch.testing.assert_close(
        torch.linalg.norm(deflected, dim=-1),
        torch.linalg.norm(reference, dim=-1),
    )


def test_forward_uses_renormalized_displacement() -> None:
    """``forward``'s pre-MLP residual update equals ``forward_displacement``.

    The MLP path is additive on top of ``shortcut + displacement``; isolating the
    attention sub-block (zeroing the MLP) lets us confirm ``forward`` actually
    applies the Eq. 12 deflection rather than a raw displacement.
    """
    torch.manual_seed(7)
    adapter = AdapterBlock(_make_block(), num_heads=2, unfreeze=[], hidden_dim=None)
    # Neutralize the MLP branch so forward's output is exactly shortcut + displacement.
    for p in adapter.mlp.parameters():
        nn.init.zeros_(p)

    torch.manual_seed(1)
    lr = torch.randn(2, 5, 16)
    hr = torch.randn(2, 5, 16)

    expected = lr + adapter.forward_displacement(adapter.norm1(lr), adapter.norm1(hr))
    torch.testing.assert_close(adapter(lr, hr), expected)


# ---------------------------------------------------------------------- AdapterBlock: disabled / base path


def test_disabled_adapter_block_reproduces_base_block() -> None:
    """Under disable, ``AdapterBlock.forward`` equals the un-adapted pretrained block.

    This is PEFT's ``disable_adapter`` contract (output identical to the base
    model). It also pins that the disabled path uses the base ``head_dim**-0.5``
    attention scale — NOT ``forward_lr``'s two-stream ``(2*head_dim)**-0.5`` — so
    it matches what ``tuner.remove()`` would restore.
    """
    torch.manual_seed(0)
    lr = torch.randn(2, 5, 16)
    hr = torch.randn(2, 5, 16)

    block = _make_block()
    expected = block(lr).detach().clone()  # un-adapted block output; HR is irrelevant

    adapter = AdapterBlock(block, num_heads=2, unfreeze=[], hidden_dim=None)
    adapter.set_enabled(False)
    torch.testing.assert_close(adapter(lr, hr), expected)


def test_disabled_adapter_block_differs_from_enabled() -> None:
    """The gate is real: the enabled dual-stream forward must differ from disabled."""
    torch.manual_seed(0)
    lr = torch.randn(2, 5, 16)
    hr = torch.randn(2, 5, 16)

    adapter = AdapterBlock(_make_block(), num_heads=2, unfreeze=[], hidden_dim=None)
    enabled = adapter(lr, hr)
    adapter.set_enabled(False)
    disabled = adapter(lr, hr)
    assert not torch.allclose(enabled, disabled)


def test_disabled_adapter_block_runs_without_hr() -> None:
    """Disabled path needs no HR stream — single-tensor invocation must work."""
    adapter = AdapterBlock(_make_block(), num_heads=2, unfreeze=[], hidden_dim=None)
    adapter.set_enabled(False)
    out = adapter(torch.randn(2, 5, 16))  # no hr_embedding
    assert out.shape == (2, 5, 16)


def test_enabled_adapter_block_single_tensor_raises_helpful_error() -> None:
    """Enabled dual-stream block invoked with one tensor raises a clear RuntimeError."""
    adapter = AdapterBlock(_make_block(), num_heads=2, unfreeze=[], hidden_dim=None)
    with pytest.raises(RuntimeError, match="dual-stream"):
        adapter(torch.randn(2, 5, 16))  # enabled by default, no hr_embedding


def test_forward_base_uses_base_scale_not_two_stream_scale() -> None:
    """``forward_base`` reproduces vanilla attention at ``head_dim**-0.5``.

    Guards the subtle distinction from ``forward_lr`` (which intentionally uses
    ``(2*head_dim)**-0.5``): the two must give different outputs on identical input.
    """
    pretrained = _make_attn(16, 2)
    ua = UntangledAttention(pretrained, num_heads=2, hidden_dim=None)
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16)

    torch.testing.assert_close(ua.forward_base(x), pretrained(x))
    assert not torch.allclose(ua.forward_base(x), ua.forward_lr(x))


# ---------------------------------------------------------------------- AdapterBlock: adapter_layer_names


def test_adapter_layer_names_declared() -> None:
    # Adapter scope is the HR QKV only — lr_qkv/proj are frozen base copies and
    # must not be bundled into the saved adapter (see _filter_adapter_state).
    assert "attn.hr_qkv" in AdapterBlock.adapter_layer_names
    assert "attn" not in AdapterBlock.adapter_layer_names


# ---------------------------------------------------------------------- BaseTunerLayer merge hooks


def test_layer_merge_and_unmerge_are_noops() -> None:
    """Activation-space layers cannot fuse into base weights: merge/unmerge change nothing."""
    adapter = AdapterBlock(_make_block(), num_heads=2, unfreeze=[], hidden_dim=None)
    before = {k: v.clone() for k, v in adapter.state_dict().items()}
    adapter.merge(safe_merge=True)
    adapter.unmerge()
    after = adapter.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
