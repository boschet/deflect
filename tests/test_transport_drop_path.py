"""Regression tests for the Eq. 12 deflection under real stochastic depth.

The shared ``_FakeBlock`` fixture wires ``drop_path1`` to ``Identity`` (so the
rest of the suite stays deterministic), which means the renormalization path in
``AdapterBlock.forward_displacement`` is never exercised with an *active* drop
path. This file injects a real per-sample stochastic-depth module to cover the
``drop_path > 0`` regime that real timm ViT backbones use.

The bug these tests pin: applying ``drop_path1`` separately to the reference and
the deflected displacement drew two *independent* masks, then divided one by the
other's norm. A sample surviving in only one path produced a zero-norm reference
or a ``0/0`` division (NaN); the magnitude-preservation contract broke. The fix
runs the rescale before a single shared ``drop_path1``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from deflect.tuners.transport.layer import AdapterBlock
from conftest import _FakeBlock


class _StochasticDropPath(nn.Module):
    """Per-sample stochastic depth mirroring timm's ``DropPath``.

    timm is not installed in the test environment, so we reproduce its semantics:
    in training, drop whole samples with probability ``drop_prob`` using a dim-0
    mask and scale the survivors by ``1/keep_prob``; in eval, act as identity.
    Drawing a *fresh* mask per call is exactly what made the two-mask bug appear.
    """

    def __init__(self, drop_prob: float) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(mask_shape).bernoulli_(keep_prob)
        return x * mask / keep_prob


DROP_PROB = 0.5
KEEP_PROB = 1.0 - DROP_PROB
BATCH, TOKENS, EMBED, HEADS = 8, 5, 16, 2


def _adapter_with_drop_path(drop_prob: float = DROP_PROB) -> AdapterBlock:
    """An ``AdapterBlock`` whose borrowed ``drop_path1`` actually drops samples."""
    torch.manual_seed(7)
    block = _FakeBlock(EMBED, HEADS)
    # AdapterBlock copies ``drop_path1`` out of the block in __init__, so the
    # stochastic module must be installed on the block *before* construction.
    block.drop_path1 = _StochasticDropPath(drop_prob)
    return AdapterBlock(block, num_heads=HEADS, unfreeze=[], hidden_dim=None)


def _inputs(adapter: AdapterBlock) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    lr = adapter.norm1(torch.randn(BATCH, TOKENS, EMBED))
    hr = adapter.norm1(torch.randn(BATCH, TOKENS, EMBED))
    return lr, hr


def test_forward_displacement_finite_under_stochastic_depth() -> None:
    """No NaN/Inf escapes ``forward_displacement`` when ``drop_path1`` is active.

    On the old two-mask code a sample dropped in the deflected path but kept in
    the reference path divides by a zero ``deflected_norm`` -> NaN, which over a
    handful of seeds is near-certain at batch 8 / drop 0.5.
    """
    adapter = _adapter_with_drop_path()
    adapter.train()
    lr, hr = _inputs(adapter)
    for seed in range(20):
        torch.manual_seed(seed)
        out = adapter.forward_displacement(lr, hr)
        assert torch.isfinite(out).all(), f"non-finite displacement at seed {seed}"


def test_forward_displacement_preserves_reference_magnitude_under_stochastic_depth() -> None:
    """Eq. 12 magnitude contract survives stochastic depth via a single shared mask.

    Each sample is dropped as a whole (every token zero) or kept with every
    token's magnitude equal to the drop-free reference magnitude scaled by
    ``1/keep_prob`` — i.e. reference and deflected share one drop realization.
    The old code mixed two masks, so a sample zeroed in one path only violated
    this (or produced NaN).
    """
    adapter = _adapter_with_drop_path()
    lr, hr = _inputs(adapter)

    # Drop-free reference magnitude: in eval the stochastic depth is a no-op.
    adapter.eval()
    ref_norm = torch.linalg.norm(adapter.ls1(adapter.attn.forward_lr(lr)), dim=-1)

    adapter.train()
    for seed in range(20):
        torch.manual_seed(seed)
        out = adapter.forward_displacement(lr, hr)
        assert torch.isfinite(out).all(), f"non-finite displacement at seed {seed}"

        out_norm = torch.linalg.norm(out, dim=-1)
        kept = torch.isclose(out_norm, ref_norm / KEEP_PROB)
        dropped = torch.isclose(out_norm, torch.zeros_like(out_norm))
        assert (kept | dropped).all(), f"magnitude not preserved at seed {seed}"
        # A drop is per-sample, so each sample must be uniformly kept or dropped.
        assert (kept.all(dim=-1) | dropped.all(dim=-1)).all(), f"split mask at seed {seed}"
