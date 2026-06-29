"""TRUE end-to-end test for ``deflect`` on a realistic ViT with real gradient flow.

Unlike the rest of the suite (a tiny 4-block synthetic ``FakeViT``), this drives the
full DEFLECT lifecycle against a real timm ``vit_small_patch16_224`` (depth 12,
embed_dim 384), falling back to a constructed realistic ViT (depth 6) when timm is
absent. It checks what synthetic fixtures cannot: wrapping/training on a backbone
deflect claims to support with gradients confined to the adapter, the DEFLECT
mathematics (Eqs. 9/10/12 of arXiv:2503.09493) against an independent oracle,
save/load output-equivalence, and the disabled path matching the base block.

Patterns mirror HF PEFT's ``tests/testing_common.py`` (peft is not installed): save/load
round-trip, disable == base, state-dict key checks, trainable-param counts. PEFT's
``_test_merge_layers`` has no weight-space analog here, so merge is asserted *refused*
and the disabled path proven bit-exact instead. Not applicable: HF Hub, quantization.
"""

# Real timm models are dynamically typed (``nn.Module.__getattr__`` -> ``Module | Tensor``),
# so pyright can't type their introspection; the tests prove correctness at runtime.
# pyright: reportIndexIssue=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import copy
import importlib.util

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from deflect import DeflectModel, TransportConfig, get_deflect_model_state_dict
from deflect.tuners.transport.layer import AdapterBlock

_HAS_TIMM = importlib.util.find_spec("timm") is not None

# Tolerances. fp32 reconstruction noise; the oracle/equivalence paths are tighter.
_ORACLE_ATOL = 1e-5  # independent Eq 9/10/12 oracle vs package
_INVARIANT_ATOL = 1e-5  # Eq 12 per-token magnitude invariant
_BITEXACT_ATOL = 1e-6  # forward_base vs base block with fused attention disabled


# Backbone: a real timm ViT when available, else a constructed realistic ViT.


class _DropPath(nn.Module):
    """Per-sample stochastic depth, mirroring timm's ``DropPath`` semantics."""

    def __init__(self, drop_prob: float) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class _Attention(nn.Module):
    """timm-style attention. ``(q*scale) @ k`` softmax form (no fused SDPA), so
    the adapter's ``forward_base`` reconstruction is bit-for-bit identical."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, num_heads)
        self.ls1 = nn.Identity()
        self.drop_path1 = _DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim)
        self.ls2 = nn.Identity()
        self.drop_path2 = _DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))


class _PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch: int, dim: int) -> None:
        super().__init__()
        self.img_size = (img_size, img_size)
        self.proj = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _ConstructedViT(nn.Module):
    """A realistic multi-block ViT satisfying DEFLECT's backbone contract.

    Used only when timm is unavailable. Real depth (6), multi-head attention,
    cls token, pos embed, final norm, and optional stochastic depth.
    """

    def __init__(
        self,
        img_size: int = 64,
        patch: int = 16,
        dim: int = 192,
        num_heads: int = 6,
        depth: int = 6,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = dim
        self.num_heads = num_heads
        self.patch_embed = _PatchEmbed(img_size, patch, dim)
        n_patches = (img_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([_Block(dim, num_heads, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(img)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


def _make_backbone(drop_path_rate: float = 0.0) -> nn.Module:
    """A real timm ViT (preferred) or a constructed realistic one.

    No caller shim needed: ``TransportModel`` reads ``num_heads`` from the block's
    attention (``block.attn.num_heads``), which both timm and the constructed ViT
    expose.
    """
    if _HAS_TIMM:
        import timm

        return timm.create_model("vit_small_patch16_224", pretrained=False, drop_path_rate=drop_path_rate)
    return _ConstructedViT(drop_path_rate=drop_path_rate)


def _embeddings(backbone: nn.Module, batch: int = 2, seed: int = 0):
    """Two real patch-embedding streams (LR + HR) and the backbone pos embed."""
    g = torch.Generator().manual_seed(seed)
    h, w = backbone.patch_embed.img_size
    img_lr = torch.randn(batch, 3, h, w, generator=g)
    img_hr = torch.randn(batch, 3, h, w, generator=g)
    lr = backbone.patch_embed(img_lr)
    hr = backbone.patch_embed(img_hr)
    return lr, hr, backbone.pos_embed


# The canonical caller loop (from TransportModel's module docstring).


def _assemble_streams(backbone, tuner, lr_embedding, hr_embedding, pos_embedding):
    hr = tuner.preprocess_hr(lr_embedding, hr_embedding)
    lr = lr_embedding + pos_embedding[:, 1:, :]
    if getattr(backbone, "cls_token", None) is not None:
        cls_lr = (backbone.cls_token + pos_embedding[:, :1, :]).expand(lr.size(0), -1, -1)
        lr = torch.cat([cls_lr, lr], dim=1)
        hr_cls = tuner.hr_cls_token()
        if hr_cls is None:  # frozen fallback keeps the two streams length-aligned
            hr_cls = backbone.cls_token
        hr = torch.cat([hr_cls.expand(hr.size(0), -1, -1), hr], dim=1)
    return lr, hr


def _drive_blocks(backbone, lr, hr):
    for blk in backbone.blocks:
        lr = blk(lr, hr) if isinstance(blk, AdapterBlock) else blk(lr)
    return lr


def _dual_stream_output(backbone, tuner, lr_e, hr_e, pos):
    lr, hr = _assemble_streams(backbone, tuner, lr_e, hr_e, pos)
    return backbone.norm(_drive_blocks(backbone, lr, hr))


def _trainable(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _frozen(model):
    return [(n, p) for n, p in model.named_parameters() if not p.requires_grad]


# Lifecycle scenario 1: wrap + freeze


def test_wrap_freezes_base_and_only_adapter_is_trainable() -> None:
    backbone = _make_backbone()
    assert any(p.requires_grad for p in backbone.parameters()), "base starts trainable"
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0, 2, 5], hidden_dim=8, hr_cls_token=True))

    trainable = _trainable(model)
    assert trainable, "expected adapter params to be trainable"
    # Only adapter-owned tensors (HR projection, T_map, HR cls) may be trainable.
    for name, _ in trainable:
        assert ("hr_qkv" in name) or ("t_map" in name) or ("hr_cls" in name), f"leaked trainable: {name}"
    # Every non-adapter param (norms, mlp, lr projections) stays frozen.
    assert all(
        not p.requires_grad
        for n, p in model.named_parameters()
        if "hr_qkv" not in n and "t_map" not in n and "hr_cls" not in n
    )


def test_print_trainable_parameters_matches_requires_grad(capsys) -> None:
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0, 2], hidden_dim=8))
    model.print_trainable_parameters()
    out = capsys.readouterr().out

    trainable = sum(p.numel() for _, p in _trainable(model))
    total = sum(p.numel() for p in model.parameters())
    assert f"trainable params: {trainable:,}" in out
    assert f"all params: {total:,}" in out
    # The adapter is a small fraction of the real backbone.
    assert 0 < trainable < total
    assert trainable / total < 0.05


# Lifecycle scenario 2: a real training step with real gradient flow


def test_real_training_step_flows_grad_to_adapter_only() -> None:
    torch.manual_seed(0)
    backbone = _make_backbone()
    backbone.eval()  # no dropout/drop-path: deterministic
    model = DeflectModel(
        backbone, TransportConfig(target_blocks=[0, 2, 5], hidden_dim=8, t_map="low_rank", t_map_dim=16)
    )
    tuner = model._tuners["default"]
    lr_e, hr_e, pos = _embeddings(backbone, seed=1)

    frozen_before = {n: p.detach().clone() for n, p in _frozen(model)}
    adapter_before = {n: p.detach().clone() for n, p in _trainable(model)}

    # Adam: scale-invariant per-parameter, so a genuinely nonzero (if small)
    # gradient produces a detectable step -- the clean "real flow" signal.
    opt = torch.optim.Adam([p for _, p in _trainable(model)], lr=1e-2)
    opt.zero_grad()
    loss = _dual_stream_output(backbone, tuner, lr_e, hr_e, pos).pow(2).mean()
    loss.backward()

    assert torch.isfinite(loss).all(), "loss must be finite"
    # Frozen/base params received NO gradient.
    assert all(p.grad is None for _, p in _frozen(model)), "a frozen param got a gradient"
    # Every adapter param received a real, finite, nonzero gradient.
    for name, p in _trainable(model):
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"
        assert p.grad.abs().sum() > 0, f"zero gradient for {name}"

    opt.step()
    # Adapter params changed; frozen base params did not.
    assert all(torch.equal(frozen_before[n], p) for n, p in _frozen(model)), "a frozen param changed"
    changed = sum(not torch.allclose(adapter_before[n], p) for n, p in _trainable(model))
    assert changed == len(adapter_before), f"only {changed}/{len(adapter_before)} adapter params moved"


# Lifecycle scenario 3: shared HR weights


def test_shared_hr_qkv_counted_once_and_trains() -> None:
    torch.manual_seed(0)
    backbone = _make_backbone()
    backbone.eval()
    model = DeflectModel(
        backbone, TransportConfig(target_blocks=[0, 1, 2], shared=True, hidden_dim=8, hr_cls_token=False)
    )

    # The shared module is the same object across adapted blocks.
    shared = backbone.blocks[0].attn.hr_qkv
    assert backbone.blocks[1].attn.hr_qkv is shared
    assert backbone.blocks[2].attn.hr_qkv is shared

    # model.parameters() yields the shared HR params exactly once (no double count).
    ids = [id(p) for p in model.parameters()]
    assert len(ids) == len(set(ids)), "model.parameters() double-counted a shared param"
    for p in shared.parameters():
        assert ids.count(id(p)) == 1

    # A training step still works through the shared weights.
    tuner = model._tuners["default"]
    lr_e, hr_e, pos = _embeddings(backbone, seed=2)
    before = {id(p): p.detach().clone() for p in shared.parameters()}
    opt = torch.optim.Adam([p for _, p in _trainable(model)], lr=1e-2)
    opt.zero_grad()
    _dual_stream_output(backbone, tuner, lr_e, hr_e, pos).pow(2).mean().backward()
    opt.step()
    assert any(not torch.allclose(before[id(p)], p) for p in shared.parameters()), "shared HR weights did not train"


# Lifecycle scenario 4: disable_adapter passthrough + enabled-single-tensor


def test_disable_adapter_passthrough_matches_unadapted_base() -> None:
    torch.manual_seed(0)
    backbone = _make_backbone()
    backbone.eval()
    g = torch.Generator().manual_seed(7)
    h, w = backbone.patch_embed.img_size
    img = torch.randn(2, 3, h, w, generator=g)
    expected = backbone(img).detach().clone()  # un-adapted base forward, captured pre-wrap

    model = DeflectModel(backbone, TransportConfig(target_blocks=[0, 2, 5]))
    with model.disable_adapter():
        got = model(img)
    # The adapted blocks run forward_base (a reconstruction); on a real timm
    # backbone the un-adapted blocks use fused SDPA, so allow fp32 tolerance.
    torch.testing.assert_close(got, expected)


def test_enabled_adapter_single_tensor_raises() -> None:
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0]))
    lr_e, _, _ = _embeddings(backbone, seed=3)
    with pytest.raises(RuntimeError, match="dual-stream"):
        backbone.blocks[0](lr_e)  # enabled AdapterBlock, single tensor -> documented error
    _ = model  # keep wrapper alive


# Lifecycle scenario 5: save / load round-trip


@pytest.mark.parametrize("safe_serialization", [True, False])
def test_save_load_round_trip_reproduces_trained_output(tmp_path, safe_serialization) -> None:
    torch.manual_seed(0)
    backbone = _make_backbone()
    backbone.eval()
    fresh = copy.deepcopy(backbone)  # identical frozen base weights, pre-wrap

    cfg = TransportConfig(target_blocks=[0, 2], hidden_dim=8, t_map="low_rank", t_map_dim=16, hr_cls_token=True)
    model = DeflectModel(backbone, cfg)
    tuner = model._tuners["default"]

    # "Train" by perturbing ONLY trainable (adapter) params -- frozen base copies
    # (lr_qkv/proj) must stay put so the fresh base reconstructs them identically.
    with torch.no_grad():
        for _, p in _trainable(model):
            p.add_(0.05)

    lr_e, hr_e, pos = _embeddings(backbone, seed=5)
    trained_out = _dual_stream_output(backbone, tuner, lr_e, hr_e, pos).detach()

    sub = tmp_path / ("safe" if safe_serialization else "bin")
    model.save_pretrained(sub, safe_serialization=safe_serialization)

    reloaded = DeflectModel.from_pretrained(fresh, sub, adapter_name="default")
    rt = reloaded._tuners["default"]
    lr_e2, hr_e2, pos2 = _embeddings(fresh, seed=5)
    reloaded_out = _dual_stream_output(fresh, rt, lr_e2, hr_e2, pos2).detach()

    torch.testing.assert_close(reloaded_out, trained_out)


def test_saved_state_contains_only_adapter_weights() -> None:
    backbone = _make_backbone()
    model = DeflectModel(
        backbone, TransportConfig(target_blocks=[0, 2], hidden_dim=8, t_map="low_rank", t_map_dim=16, hr_cls_token=True)
    )
    sd = get_deflect_model_state_dict(model)
    assert sd, "expected adapter weights"
    # HR projection + T_map + HR cls only; never the frozen base copies.
    assert any("hr_qkv" in k for k in sd)
    assert any("t_map" in k for k in sd)
    assert any("hr_cls" in k for k in sd)
    for k in sd:
        assert "lr_qkv" not in k, f"frozen base copy leaked into checkpoint: {k}"
        assert ".proj." not in k, f"frozen base copy leaked into checkpoint: {k}"
        assert "norm1" not in k and "norm2" not in k and "mlp" not in k, f"frozen base copy leaked: {k}"


# Lifecycle scenario 6: merge refusal / unload


def test_merge_and_unload_refuses_activation_space() -> None:
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0, 2]))
    with pytest.raises(RuntimeError, match="cannot fuse activation-space"):
        model.merge_and_unload()


def test_unload_returns_unadapted_base() -> None:
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0, 2, 5]))
    base = model.unload()
    assert base is backbone
    assert all("Adapter" not in type(blk).__name__ for blk in backbone.blocks), "blocks not restored"


# Lifecycle scenario 7: drop-path NaN regression (commit c1ec49a)


def test_drop_path_no_nan_over_many_iterations() -> None:
    torch.manual_seed(0)
    backbone = _make_backbone(drop_path_rate=0.5)
    backbone.train()  # stochastic depth ACTIVE -- the regime that exposed the bug
    # Later blocks carry substantial drop probability under the linear schedule.
    model = DeflectModel(backbone, TransportConfig(target_blocks=[6, 8, 10], hidden_dim=8))
    tuner = model._tuners["default"]
    lr_e, hr_e, pos = _embeddings(backbone, batch=8, seed=9)

    opt = torch.optim.Adam([p for _, p in _trainable(model)], lr=1e-2)
    for it in range(20):
        opt.zero_grad()
        out = _dual_stream_output(backbone, tuner, lr_e, hr_e, pos)
        assert torch.isfinite(out).all(), f"non-finite forward at iter {it}"
        loss = out.pow(2).mean()
        loss.backward()
        for name, p in _trainable(model):
            assert p.grad is None or torch.isfinite(p.grad).all(), f"non-finite grad {name} at iter {it}"
        opt.step()


# Lifecycle scenario 8 (optional): multiple adapters add/set/delete


def test_multi_adapter_add_set_delete() -> None:
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0]))
    model.add_adapter("second", TransportConfig(target_blocks=[1]))
    assert set(model.peft_config) == {"default", "second"}
    assert model.active_adapter == "second"

    model.set_adapter(["default", "second"])
    assert model.active_adapters == ["default", "second"]

    model.delete_adapter("second")
    assert "second" not in model._tuners
    assert "Adapter" not in type(backbone.blocks[1]).__name__  # block 1 restored
    assert type(backbone.blocks[0]).__name__ == "AdapterBlock"  # block 0 still adapted


def test_loading_with_is_trainable_false_freezes(tmp_path) -> None:
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0], hidden_dim=8))
    model.save_pretrained(tmp_path)
    fresh = _make_backbone()
    # default is_trainable=False -> inference_mode -> all adapter params frozen
    reloaded = DeflectModel.from_pretrained(fresh, tmp_path, adapter_name="default")
    assert all(not p.requires_grad for p in reloaded._tuners["default"].parameters())


# MATHEMATICAL CORRECTNESS: independent oracle for Eqs. 9/10/12
#
# The oracle recomputes the DEFLECT equations from raw weights with plain
# torch (F.linear + a from-scratch attention), never calling deflect's
# attention internals, and asserts the package matches it. Mirrors how PEFT
# proves LoRA's delta-weight math by independent recomputation rather than
# internal consistency.


def _heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, n, e = x.shape
    return x.reshape(b, n, num_heads, e // num_heads).permute(0, 2, 1, 3)


def _merge(x: torch.Tensor) -> torch.Tensor:
    b, h, n, d = x.shape
    return x.permute(0, 2, 1, 3).reshape(b, n, h * d)


def _oracle_full_rank_model():
    """A full-rank (hidden_dim=None) adapter so lr_qkv AND hr_qkv are single
    Linears -- lets the oracle recompute everything from raw .weight/.bias."""
    torch.manual_seed(0)
    backbone = _make_backbone()
    backbone.eval()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0], hidden_dim=None, hr_cls_token=False))
    return backbone, model


def test_oracle_untangled_attention_eq9_eq10() -> None:
    backbone, _ = _oracle_full_rank_model()
    attn = backbone.blocks[0].attn
    nh, hd = attn.num_heads, attn.head_dim
    scale = float(2 * hd) ** -0.5  # two-stream temperature

    torch.manual_seed(3)
    lr = torch.randn(2, 7, backbone.embed_dim)
    hr = torch.randn(2, 7, backbone.embed_dim)

    def split(lin, x):
        q, k, v = F.linear(x, lin.weight, lin.bias).chunk(3, dim=-1)
        return _heads(q, nh), _heads(k, nh), _heads(v, nh)

    lq, lk, lv = split(attn.lr_qkv, lr)
    hq, hk, hv = split(attn.hr_qkv, hr)
    # Eq. 10: summed query/key. Eq. 9: summed value.
    scores = torch.softmax(((lq + hq) @ (lk + hk).transpose(-2, -1)) * scale, dim=-1)
    oracle = F.linear(_merge(scores @ (lv + hv)), attn.proj.weight, attn.proj.bias)

    package = attn(lr, hr)
    assert torch.allclose(oracle, package, atol=_ORACLE_ATOL), (
        f"Eq 9/10 mismatch: maxerr {(oracle - package).abs().max().item():.2e}"
    )


def test_oracle_displacement_eq12() -> None:
    backbone, _ = _oracle_full_rank_model()
    blk = backbone.blocks[0]
    attn = blk.attn
    nh, hd = attn.num_heads, attn.head_dim
    scale = float(2 * hd) ** -0.5

    torch.manual_seed(4)
    lr = torch.randn(2, 7, backbone.embed_dim)
    hr = torch.randn(2, 7, backbone.embed_dim)

    def split(lin, x):
        q, k, v = F.linear(x, lin.weight, lin.bias).chunk(3, dim=-1)
        return _heads(q, nh), _heads(k, nh), _heads(v, nh)

    lq, lk, lv = split(attn.lr_qkv, lr)
    hq, hk, hv = split(attn.hr_qkv, hr)
    deflected_att = F.linear(
        _merge(torch.softmax(((lq + hq) @ (lk + hk).transpose(-2, -1)) * scale, dim=-1) @ (lv + hv)),
        attn.proj.weight,
        attn.proj.bias,
    )
    # Reference: single-stream LR attention at the two-stream temperature.
    reference = F.linear(
        _merge(torch.softmax((lq @ lk.transpose(-2, -1)) * scale, dim=-1) @ lv),
        attn.proj.weight,
        attn.proj.bias,
    )
    ref_norm = torch.linalg.norm(reference, dim=-1, keepdim=True)
    # Eq. 12: keep deflected direction, restore reference magnitude (ls1/drop_path
    # are Identity / inactive in eval).
    oracle = F.normalize(deflected_att, dim=-1) * ref_norm

    package = blk.forward_displacement(lr, hr)
    assert torch.allclose(oracle, package, atol=_ORACLE_ATOL), (
        f"Eq 12 mismatch: maxerr {(oracle - package).abs().max().item():.2e}"
    )


def test_eq12_magnitude_invariant_end_to_end() -> None:
    """Eq. 12 invariant on the real backbone: per token, the deflected
    displacement's L2 norm equals the LR-only reference displacement's norm."""
    backbone, _ = _oracle_full_rank_model()
    blk = backbone.blocks[0]

    torch.manual_seed(5)
    lr = blk.norm1(torch.randn(2, 7, backbone.embed_dim))
    hr = blk.norm1(torch.randn(2, 7, backbone.embed_dim))

    deflected = blk.forward_displacement(lr, hr)
    reference = blk.forward_lr_displacement(lr)  # the Eq. 12 reference (ls1 . forward_lr)
    d_norm = torch.linalg.norm(deflected, dim=-1)
    r_norm = torch.linalg.norm(reference, dim=-1)
    assert torch.allclose(d_norm, r_norm, atol=_INVARIANT_ATOL), (
        f"magnitude invariant broken: maxerr {(d_norm - r_norm).abs().max().item():.2e}"
    )


def test_forward_base_reproduces_base_block_bit_for_bit() -> None:
    """Activation-space analog of PEFT's merge-equivalence: the disabled path
    (forward_base at base temperature) reconstructs the un-adapted block exactly.

    Compared against the block's attention with fused SDPA disabled, the
    reconstruction is bit-for-bit (the package recomputes the same arithmetic)."""
    torch.manual_seed(0)
    backbone = _make_backbone()
    backbone.eval()
    reference_block = copy.deepcopy(backbone.blocks[0])
    # Force the non-fused arithmetic the adapter reconstructs.
    if hasattr(reference_block.attn, "fused_attn"):
        reference_block.attn.fused_attn = False

    model = DeflectModel(backbone, TransportConfig(target_blocks=[0]))
    adapter = backbone.blocks[0]
    assert isinstance(adapter, AdapterBlock)
    adapter.set_enabled(False)

    torch.manual_seed(6)
    x = torch.randn(2, 7, backbone.embed_dim)
    expected = reference_block(x)
    got = adapter.forward_base(x)
    assert torch.allclose(got, expected, atol=_BITEXACT_ATOL), (
        f"forward_base not bit-exact: maxerr {(got - expected).abs().max().item():.2e}"
    )
    _ = model


# KNOWN GAPS -- regression-pinned discovered findings (reported, not papered).


@pytest.mark.skipif(not _HAS_TIMM, reason="needs a real timm ViT")
def test_timm_vit_wraps_via_block_num_heads() -> None:
    """A stock timm ViT wraps with no caller shim.

    timm keeps the head count per block (``block.attn.num_heads``), not at the
    model level; ``TransportModel._inject`` reads it from the block — the same
    place ``UntangledAttention`` reads ``embed_dim`` from — so wrapping a stock
    timm ViT just works. (Previously this raised ``AttributeError`` on the
    missing ``model.num_heads``.)
    """
    import timm

    raw = timm.create_model("vit_small_patch16_224", pretrained=False)
    assert not hasattr(raw, "num_heads"), "timm exposes num_heads per block, not model-level"
    model = DeflectModel(raw, TransportConfig(target_blocks=[0]))
    adapted = model.base_model.blocks[0]
    assert type(adapted).__name__ == "AdapterBlock"
    assert adapted.attn.num_heads == raw.blocks[1].attn.num_heads


def test_modules_to_save_persisted_and_reloaded(tmp_path) -> None:
    """modules_to_save is trainable AND survives save/load.

    A base submodule named in ``modules_to_save`` is unfrozen, persisted under
    ``<adapter>.modules_to_save.<module>.<param>`` keys, and restored on reload —
    matching PEFT, which also persists modules_to_save. (Previously the trained
    weights were silently dropped from the checkpoint.)
    """
    backbone = _make_backbone()
    model = DeflectModel(backbone, TransportConfig(target_blocks=[0], modules_to_save=["blocks.5"]))
    assert all(p.requires_grad for p in backbone.blocks[5].parameters())

    # Mutate blocks.5 so a real reload is distinguishable from a fresh init.
    with torch.no_grad():
        for p in backbone.blocks[5].parameters():
            p.add_(1.0)
    trained = {k: v.clone() for k, v in backbone.blocks[5].state_dict().items()}

    # Persisted under the reserved namespace...
    sd = get_deflect_model_state_dict(model)
    assert any(k.startswith("default.modules_to_save.blocks.5.") for k in sd)

    # ...and restored into a fresh model on reload.
    model.save_pretrained(tmp_path)
    reloaded = DeflectModel.from_pretrained(_make_backbone(), tmp_path, adapter_name="default", is_trainable=True)
    for k, v in trained.items():
        torch.testing.assert_close(reloaded.base_model.blocks[5].state_dict()[k], v)
