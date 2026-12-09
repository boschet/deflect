"""Shared test doubles and helpers (plain module; fixtures live in ``conftest.py``).

* Fake backbones matching DEFLECT's backbone contract (``blocks``, ``embed_dim``,
  ``num_heads``; each block exposes ``norm1, norm2, ls1, ls2, drop_path1,
  drop_path2, mlp, attn.qkv, attn.proj``), so tests stay fast and offline.
  ``FakeViTWithCls`` also exposes a ``cls_token``; ``FakeDetector`` exposes the
  backbone at ``backbone``.
* ``StochasticDropPath``: timm's per-sample stochastic depth, for drop-path tests.
* ``assemble_streams`` / ``drive_blocks``: the canonical caller loop documented in
  ``deflect.tuners.transport.model``.
* ``weights_file``: the weight file a save must produce (skips safetensors cases
  when safetensors is not installed, instead of passing on the ``.bin`` fallback).
"""

from __future__ import annotations

import importlib.util

import pytest
import torch
from torch import nn

from deflect.constants import SAFETENSORS_WEIGHTS_NAME, WEIGHTS_NAME
from deflect.tuners.transport.layer import AdapterBlock

EMBED_DIM = 16
NUM_HEADS = 2
DEPTH = 4


class _Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class FakeAttn(nn.Module):
    """Minimal stand-in for timm's ``Attention``: exposes ``qkv`` and ``proj``."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj(out)


class _FakeMlp(nn.Module):
    def __init__(self, embed_dim: int = EMBED_DIM) -> None:
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(embed_dim * 2, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class FakeBlock(nn.Module):
    """A timm-style ViT block with the submodules ``AdapterBlock`` copies out."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = FakeAttn(embed_dim, num_heads)
        self.ls1 = _Identity()
        self.drop_path1 = _Identity()
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = _FakeMlp(embed_dim)
        self.ls2 = _Identity()
        self.drop_path2 = _Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))


class FakeViT(nn.Module):
    """Tiny ViT-like backbone satisfying the DEFLECT TransportModel contract.

    No ``cls_token`` — use :class:`FakeViTWithCls` when that is needed.
    """

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        depth: int = DEPTH,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.blocks = nn.ModuleList([FakeBlock(embed_dim, num_heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x)
        return x


class FakeViTWithCls(FakeViT):
    """FakeViT that also exposes a ``cls_token`` Parameter (timm/DINOv2 style)."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        num_heads: int = NUM_HEADS,
        depth: int = DEPTH,
    ) -> None:
        super().__init__(embed_dim, num_heads, depth)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))


class FakeDetector(nn.Module):
    """Detector exposing a ViT-like ``backbone`` (the other supported contract)."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS, depth: int = DEPTH) -> None:
        super().__init__()
        self.backbone = FakeViT(embed_dim, num_heads, depth)


class StochasticDropPath(nn.Module):
    """Per-sample stochastic depth with timm ``DropPath`` semantics.

    In training, drop whole samples with probability ``drop_prob`` using a dim-0
    mask and scale the survivors by ``1/keep_prob``; in eval, act as identity.
    Each call draws a fresh mask.
    """

    def __init__(self, drop_prob: float) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep_prob)
        return x * mask / keep_prob


def assemble_streams(backbone, tuner, lr_embedding, hr_embedding, pos_embedding):
    """The canonical stream assembly from the ``TransportModel`` module docstring."""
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


def drive_blocks(backbone, lr, hr):
    """The canonical block loop: adapted blocks take both streams, the rest only LR."""
    for blk in backbone.blocks:
        lr = blk(lr, hr) if isinstance(blk, AdapterBlock) else blk(lr)
    return lr


HAS_SAFETENSORS = importlib.util.find_spec("safetensors") is not None


def weights_file(safe_serialization: bool) -> str:
    """The adapter weight file ``save_pretrained(safe_serialization=...)`` must write.

    Skips the safetensors case when safetensors is not installed: the save would
    silently fall back to ``.bin`` and the test would not exercise safetensors.
    """
    if safe_serialization and not HAS_SAFETENSORS:
        pytest.skip("safetensors is not installed; the safetensors path cannot be exercised")
    return SAFETENSORS_WEIGHTS_NAME if safe_serialization else WEIGHTS_NAME
