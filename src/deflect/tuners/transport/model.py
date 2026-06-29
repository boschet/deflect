"""TransportModel: a BaseTuner that swaps blocks for DEFLECT ``AdapterBlock``s.

TRANSPORT is a dual-stream method, so the wrapper deliberately does not invent a
full model forward. It injects ``AdapterBlock``s and owns the auxiliary trainable
pieces (the HR pre-transform ``T_map`` and an optional trainable HR CLS token);
the caller assembles the two streams and drives the block loop. The canonical
caller pattern is:

    hr = tuner.preprocess_hr(lr_embedding, hr_embedding)         # T_map + norm match
    lr = lr_embedding + pos_embedding[:, 1:, :]                  # caller adds pos embed
    if backbone.cls_token is not None:                           # prepend CLS to both streams
        cls_lr = (backbone.cls_token + pos_embedding[:, :1, :]).expand(lr.size(0), -1, -1)
        lr = torch.cat([cls_lr, lr], dim=1)
        hr_cls = tuner.hr_cls_token()                            # None when hr_cls_token=False
        if hr_cls is None:                                       # reuse frozen backbone CLS to align streams
            hr_cls = backbone.cls_token
        hr = torch.cat([hr_cls.expand(hr.size(0), -1, -1), hr], dim=1)
    for blk in backbone.blocks:                                  # caller drives blocks
        lr = blk(lr, hr) if isinstance(blk, AdapterBlock) else blk(lr)
    out = backbone.norm(lr)

The ``hr_cls`` guard matters when ``hr_cls_token=False`` leaves no trainable HR
CLS: the LR stream still gets a CLS, so the frozen backbone CLS fills the HR slot
to keep the two streams length-aligned for the cross-attention.

See arXiv:2503.09493 for the method; the PEFT-shaped lifecycle (config / wrapper
/ registry / save-load) mirrors Hugging Face PEFT (Apache-2.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from ..tuners_utils import BaseTuner
from .layer import AdapterBlock

if TYPE_CHECKING:
    from .config import TransportConfig


class TransportModel(BaseTuner):
    """In-place block replacement for DINO-style ViT backbones.

    Backbone contract (timm/DINOv2-style):
        * ``model.blocks`` — ``nn.ModuleList`` of transformer blocks
        * blocks expose ``norm1, norm2, ls1, ls2, drop_path1, drop_path2, mlp, attn``
        * ``block.attn.num_heads`` — int (timm/DINOv2 keep head count per block);
          a model-level ``model.num_heads`` is accepted as a fallback.
        * ``model.embed_dim`` — int
        * ``model.cls_token`` — ``nn.Parameter`` (when ``hr_cls_token=True``)

    Backbones with a single ``drop_path`` and no ``ls1``/``ls2`` are NOT supported
    here — pre-shim the block before injection if needed.
    """

    config: TransportConfig

    def _inject(self) -> None:
        target = self._resolve_backbone()
        layers = self._resolve_layers(target)
        self._original_blocks: dict[int, nn.Module] = {}

        for layer_idx in layers:
            block = target.blocks[layer_idx]
            if isinstance(block, AdapterBlock):
                msg = (
                    f"Block {layer_idx} is already wrapped by a Transport adapter. "
                    "Overlapping Transport adapters on the same block are unsupported "
                    "(the second injection would read the first adapter's "
                    "UntangledAttention as if it were a plain attention module). "
                    "Target disjoint blocks, or delete the existing adapter first."
                )
                raise RuntimeError(msg)
            self._original_blocks[layer_idx] = block
            adapter = AdapterBlock(
                pretrained_block=block,
                num_heads=self._num_heads(block, target),
                unfreeze=self.config.unfreeze,
                hidden_dim=self._rank_for_layer(layer_idx),
            )
            target.blocks[layer_idx] = adapter
            self._injected[f"block_{layer_idx}"] = adapter

        if self.config.shared and len(layers) > 1:
            self._share_hr_qkv(layers, target)

        self._build_aux_modules(target)

    @staticmethod
    def _num_heads(block: nn.Module, target: nn.Module) -> int:
        """Head count from the block's attention (timm/DINOv2 keep it per block,
        like ``embed_dim``), with a model-level ``num_heads`` fallback."""
        num_heads = getattr(block.attn, "num_heads", None)
        if num_heads is None:
            num_heads = getattr(target, "num_heads", None)
        if num_heads is None:
            msg = (
                "Cannot determine the attention head count: neither "
                "block.attn.num_heads nor model.num_heads is set. ViT backbones "
                "(timm/DINOv2) expose num_heads on the attention module."
            )
            raise AttributeError(msg)
        return num_heads

    # ------------------------------------------------------------------ aux

    def _build_aux_modules(self, target: nn.Module) -> None:
        """Build the HR pre-transform (``T_map``) and the optional HR CLS token."""
        embed_dim = target.embed_dim

        if self.config.t_map == "low_rank":
            d = self.config.t_map_dim
            t_map: nn.Module = nn.Sequential(
                nn.Linear(embed_dim, d), nn.ReLU(),
                nn.Linear(d, d), nn.ReLU(),
                nn.Linear(d, d), nn.ReLU(),
                nn.Linear(d, d), nn.ReLU(),
                nn.Linear(d, embed_dim),
            )
        else:
            t_map = nn.Identity()
        self._injected["t_map"] = t_map

        if self.config.hr_cls_token and getattr(target, "cls_token", None) is not None:
            hr_cls = nn.Parameter(target.cls_token.data.clone(), requires_grad=True)
            holder = nn.Module()
            holder.register_parameter("hr_cls_token", hr_cls)
            self._injected["hr_cls"] = holder

    # ------------------------------------------------------------------ helpers exposed to caller

    def preprocess_hr(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        """Pre-transform the HR stream and rescale it to match the LR norm.

        Applies ``T_map`` to the HR embedding, then rescales each token so the HR
        norm equals the LR norm. Callers must invoke this before the block loop:
        the per-block deflection (Eq. 12) assumes both streams enter at a
        comparable scale.
        """
        hr = self._injected["t_map"](hr_embedding)
        if torch.isnan(hr).any():
            msg = "NaN in HR embedding after T_map."
            raise ValueError(msg)
        hr_norm = torch.linalg.norm(hr, dim=-1, keepdim=True)
        lr_norm = torch.linalg.norm(lr_embedding, dim=-1, keepdim=True)
        return hr / hr_norm * lr_norm

    def hr_cls_token(self) -> torch.Tensor | None:
        """Return the trainable HR CLS parameter, or None if unallocated."""
        holder = self._injected.get("hr_cls")
        return None if holder is None else holder.hr_cls_token

    # ------------------------------------------------------------------ resolution

    def _resolve_backbone(self) -> nn.Module:
        if hasattr(self.model, "blocks"):
            return self.model
        if hasattr(self.model, "backbone") and hasattr(self.model.backbone, "blocks"):
            return self.model.backbone
        msg = "TransportModel requires `model.blocks` or `model.backbone.blocks` (DINO-style ViT)."
        raise AttributeError(msg)

    def _resolve_layers(self, target: nn.Module) -> list[int]:
        spec = self.config.target_blocks
        # PEFT-compatible alias: ``layers_to_transform`` falls back if ``target_blocks`` is unset.
        if spec is None:
            alias = self.config.layers_to_transform
            spec = [alias] if isinstance(alias, int) else alias
        n = len(target.blocks)
        if spec is None:
            return list(range(n))
        if isinstance(spec, str):
            return _layer_strategy(spec, n)
        return list(spec)

    def _rank_for_layer(self, layer_idx: int) -> int | None:
        """Per-block rank override via ``rank_pattern={"<idx>": <rank>}``."""
        return self.config.rank_pattern.get(str(layer_idx), self.config.hidden_dim)

    def _share_hr_qkv(self, layers: list[int], target: nn.Module) -> None:
        """Tie the HR projection across adapted blocks to one shared module.

        Sharing the whole ``hr_qkv`` module works whether it is a ``Linear``
        (full rank) or a ``Sequential`` (low rank); ``BaseTuner.parameters``
        deduplicates the tied parameters so trainable counts stay correct.
        """
        first = target.blocks[layers[0]].attn
        for idx in layers[1:]:
            target.blocks[idx].attn.hr_qkv = first.hr_qkv

    def remove(self) -> None:
        target = self._resolve_backbone()
        for idx, original in self._original_blocks.items():
            target.blocks[idx] = original
        self._injected.clear()
        self._original_blocks.clear()
        self._aux_holder = nn.ModuleDict()  # drop registered aux modules too


def _layer_strategy(name: str, n: int) -> list[int]:
    if name == "all":
        return list(range(n))
    if name == "early":
        return list(range(min(3, n)))
    if name == "middle":
        mid = n // 2
        return list(range(max(0, mid - 1), min(n, mid + 2)))
    if name == "late":
        return list(range(max(0, n - 3), n))
    msg = f"Unknown target_blocks strategy: {name!r}"
    raise ValueError(msg)
