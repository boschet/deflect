"""DEFLECT layer modules: ``UntangledAttention`` and ``AdapterBlock``.

Direct port of ``VMarsocci/DEFLECT/adapters/adapters.py``. The dual-stream
attention mixes LR (RGB / pretrained-domain) embeddings with HR (spectral)
embeddings via a four-way attention sum, then renormalizes the displacement
to match the LR-only displacement norm.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..tuners_utils import BaseTunerLayer


class UntangledAttention(nn.Module):
    """Cross-attention between LR and HR streams; mirrors DEFLECT paper."""

    def __init__(self, pretrained_attn: nn.Module, num_heads: int, hidden_dim: int | None) -> None:
        super().__init__()
        self.num_heads = num_heads
        embed_dim = pretrained_attn.qkv.weight.shape[1]
        self.head_dim = embed_dim // num_heads
        self.scale = float(2 * self.head_dim) ** -0.5
        qkv_bias = pretrained_attn.qkv.bias is not None

        self.lr_qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)

        if hidden_dim is None:
            self.hr_qkv: nn.Module = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        else:
            self.hr_qkv = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim, bias=qkv_bias),
                nn.Linear(hidden_dim, embed_dim * 3, bias=qkv_bias),
            )

        self.proj = nn.Linear(embed_dim, embed_dim)

        # Load + freeze pretrained LR params
        self.lr_qkv.weight.data = pretrained_attn.qkv.weight.data
        self.lr_qkv.weight.requires_grad = False
        if qkv_bias:
            self.lr_qkv.bias.data = pretrained_attn.qkv.bias.data
            self.lr_qkv.bias.requires_grad = False
        self.proj.weight.data = pretrained_attn.proj.weight.data
        self.proj.weight.requires_grad = False
        self.proj.bias.data = pretrained_attn.proj.bias.data
        self.proj.bias.requires_grad = False

    def forward_lr(self, lr_embedding: torch.Tensor) -> torch.Tensor:
        b, n, d = lr_embedding.shape
        qkv = self.lr_qkv(lr_embedding).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj(x)

    def forward(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        b, n, d = lr_embedding.shape
        lr_qkv = self.lr_qkv(lr_embedding).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        lr_q, lr_k, lr_v = lr_qkv.unbind(0)
        lr_q = lr_q * self.scale

        hr_qkv = self.hr_qkv(hr_embedding).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        hr_q, hr_k, hr_v = hr_qkv.unbind(0)
        hr_q = hr_q * self.scale

        attn = (lr_q @ lr_k.transpose(-2, -1)) + (lr_q @ hr_k.transpose(-2, -1)) \
             + (hr_q @ lr_k.transpose(-2, -1)) + (hr_q @ hr_k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        v = lr_v + hr_v
        x = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.proj(x)


class AdapterBlock(BaseTunerLayer):
    """Replaces a transformer block with a DEFLECT-adapted dual-stream block."""

    adapter_layer_names = ("attn",)

    def __init__(self, pretrained_block: nn.Module, num_heads: int, unfreeze: list[str], hidden_dim: int | None) -> None:
        super().__init__()
        self.norm1 = pretrained_block.norm1
        self.ls1 = pretrained_block.ls1
        self.drop_path1 = pretrained_block.drop_path1
        self.norm2 = pretrained_block.norm2
        self.mlp = pretrained_block.mlp
        self.ls2 = pretrained_block.ls2
        self.drop_path2 = pretrained_block.drop_path2

        for p in self.parameters():
            p.requires_grad_(False)
        if "norm2" in unfreeze:
            self.norm2.requires_grad_(True)
        if "ls1" in unfreeze:
            self.ls1.requires_grad_(True)
        if "ls2" in unfreeze:
            self.ls2.requires_grad_(True)

        self.attn = UntangledAttention(pretrained_block.attn, num_heads, hidden_dim)

    def forward_lr_displacement(self, lr_embedding: torch.Tensor) -> torch.Tensor:
        """LR-only displacement, used as the renormalization reference."""
        return self.drop_path1(self.ls1(self.attn.forward_lr(lr_embedding)))

    def forward(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        shortcut_1 = lr_embedding
        lr_embedding = self.norm1(lr_embedding)
        hr_embedding = self.norm1(hr_embedding)

        lr_d = self.forward_lr_displacement(lr_embedding)
        ref_norm = torch.linalg.norm(lr_d, dim=-1).unsqueeze(-1)

        d1 = self.drop_path1(self.ls1(self.attn(lr_embedding, hr_embedding)))
        d1_norm = torch.linalg.norm(d1, dim=-1).unsqueeze(-1)
        d1 = d1 / d1_norm * ref_norm

        shortcut_2 = shortcut_1 + d1
        d2 = self.drop_path2(self.ls2(self.mlp(self.norm2(shortcut_2))))
        return shortcut_2 + d2
