"""TransportModel: BaseTuner that swaps blocks for DEFLECT AdapterBlocks.

Owns the auxiliary trainable params that the original ``TransportAdapter``
keeps on the wrapper (``T`` MLP and ``hr_cls_token``). Caller's forward loop:

    hr = tuner.preprocess_hr(lr_embedding, hr_embedding)         # T_map + norm match
    lr = lr_embedding + pos_embedding[:, 1:, :]                  # caller adds pos embed
    if backbone.cls_token is not None:                           # caller prepends CLS
        cls_lr = backbone.cls_token + pos_embedding[:, :1, :]
        lr = torch.cat([cls_lr.expand(lr.size(0), -1, -1), lr], dim=1)
        hr_cls = tuner.hr_cls_token()
        hr = torch.cat([hr_cls.expand(hr.size(0), -1, -1), hr], dim=1)
    for blk in backbone.blocks:                                  # caller drives blocks
        lr = blk(lr, hr) if isinstance(blk, AdapterBlock) else blk(lr)

The ``adapter_layers == [-1]`` shared-block-expansion mode of the original
(``adapters.py:563-578``) is intentionally not ported — it passes ``hr_scale``
where ``unfreeze`` is expected and a nonexistent ``depth`` kwarg, and is just a
degenerate case of ``shared=True`` with deeper sharing.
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
        * ``model.num_heads`` — int
        * ``model.embed_dim`` — int
        * ``model.cls_token`` — ``nn.Parameter`` (when ``hr_cls_token=True``)

    ``dino_mc``-style backbones (single ``drop_path``, no ``ls1``/``ls2``) are
    NOT supported here — pre-shim the block before injection if needed.
    """

    config: TransportConfig

    def _inject(self) -> None:
        target = self._resolve_backbone()
        layers = self._resolve_layers(target)
        self._original_blocks: dict[int, nn.Module] = {}

        for layer_idx in layers:
            block = target.blocks[layer_idx]
            self._original_blocks[layer_idx] = block
            adapter = AdapterBlock(
                pretrained_block=block,
                num_heads=target.num_heads,
                unfreeze=self.config.unfreeze,
                hidden_dim=self._rank_for_layer(layer_idx),
            )
            target.blocks[layer_idx] = adapter
            self._injected[f"block_{layer_idx}"] = adapter

        if self.config.shared and len(layers) > 1:
            self._share_hr_qkv(layers, target)

        self._build_aux_modules(target)

    # ------------------------------------------------------------------ aux

    def _build_aux_modules(self, target: nn.Module) -> None:
        """Build T_map MLP and HR CLS token. Mirrors ``TransportAdapter.__init__``."""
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
        """Apply T_map and rescale HR norm to match LR norm.

        Replicates ``TransportAdapter.forward_embeddings`` (steps 1-3 of the
        original). Caller must invoke this before the block loop; per-block
        renormalization inside ``AdapterBlock`` assumes both streams are
        comparably scaled.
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
        # NOTE: original DEFLECT shares ``hr_qkv.weight`` and ``hr_qkv.bias`` separately
        # (``adapters.py:591-596``), which AttributeErrors when ``hidden_dim`` makes
        # ``hr_qkv`` a ``Sequential``. We share the whole module → equivalent for the
        # full-rank case and strictly more correct for the low-rank case.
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
