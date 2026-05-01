"""Shared fixtures for deflect tests.

Provides a tiny synthetic ViT-like backbone matching DEFLECT's contract
(``model.blocks``, ``num_heads``, ``embed_dim``; each block exposes
``norm1, norm2, ls1, ls2, drop_path1, drop_path2, mlp, attn.qkv, attn.proj``)
so tests stay fast and offline.

The ``FakeViTWithCls`` variant also exposes a ``cls_token`` Parameter, which
``TransportModel._build_aux_modules`` reads when ``hr_cls_token=True``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

EMBED_DIM = 16
NUM_HEADS = 2
DEPTH = 4


class _Identity(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _FakeAttn(nn.Module):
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


class _FakeBlock(nn.Module):
    """A timm-style ViT block with the submodules ``AdapterBlock`` copies out."""

    def __init__(self, embed_dim: int = EMBED_DIM, num_heads: int = NUM_HEADS) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = _FakeAttn(embed_dim, num_heads)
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
        self.blocks = nn.ModuleList([_FakeBlock(embed_dim, num_heads) for _ in range(depth)])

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


@pytest.fixture
def vit() -> FakeViT:
    torch.manual_seed(0)
    return FakeViT()


@pytest.fixture
def vit_with_cls() -> FakeViTWithCls:
    torch.manual_seed(0)
    return FakeViTWithCls()


@pytest.fixture
def deep_vit() -> FakeViT:
    """8-block ViT for testing strategy keywords (early/middle/late)."""
    torch.manual_seed(0)
    return FakeViT(depth=8)


@pytest.fixture
def detector() -> FakeDetector:
    torch.manual_seed(0)
    return FakeDetector()
