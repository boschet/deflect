"""TransportModel: a BaseTuner that swaps blocks for DEFLECT ``AdapterBlock``s.

TRANSPORT is a dual-stream method, so the wrapper deliberately does not invent a
full model forward. It injects ``AdapterBlock``s and owns the auxiliary trainable
pieces (the HR pre-transform ``T_map`` and an optional trainable HR CLS token);
the caller assembles the two streams and drives the block loop. With
``tuner = deflect_model.tuners[adapter_name]``, the canonical caller pattern is:

    hr = tuner.preprocess_hr(lr_embedding, hr_embedding)         # T_map + norm match
    lr = lr_embedding + pos_embedding[:, 1:, :]                  # caller adds pos embed
    if getattr(backbone, "cls_token", None) is not None:         # prepend CLS to both streams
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
from torch import nn

from deflect.tuners.tuners_utils import BaseTuner, adapter_factory_kwargs

from .layer import AdapterBlock

if TYPE_CHECKING:
    from .config import TransportConfig


class TransportModel(BaseTuner):
    """In-place block replacement for DINO-style ViT backbones.

    Backbone contract (timm/DINOv2-style), at ``model`` or ``model.backbone``:
        * ``blocks`` — ``nn.ModuleList`` of transformer blocks
        * blocks expose ``norm1, norm2, ls1, ls2, drop_path1, drop_path2, mlp, attn``
          with ``attn.qkv`` and ``attn.proj``
        * ``block.attn.num_heads`` — int (timm/DINOv2 keep head count per block);
          a model-level ``num_heads`` is accepted as a fallback.
        * ``embed_dim`` — int
        * ``cls_token`` — ``nn.Parameter`` (when ``hr_cls_token=True``)

    Backbones with a single ``drop_path`` and no ``ls1``/``ls2`` are NOT supported
    here — pre-shim the block before injection if needed.
    """

    config: TransportConfig

    def _inject(self, model: nn.Module) -> None:
        prefix, target = self._resolve_backbone(model)
        indices = self._resolve_layers(target)
        for idx in indices:
            if isinstance(target.blocks[idx], AdapterBlock):
                msg = (
                    f"Block {idx} is already wrapped by a Transport adapter. "
                    "Overlapping Transport adapters on the same block are unsupported "
                    "(the second injection would read the first adapter's "
                    "UntangledAttention as if it were a plain attention module). "
                    "Target disjoint blocks, or delete the existing adapter first."
                )
                raise RuntimeError(msg)  # noqa: TRY004 - a state conflict, not a wrong argument type

        # Build everything first and swap last, so that a failure leaves no adapted block behind
        # (blocks before aux, the order in which their initial weights draw from the RNG).
        adapters: dict[str, AdapterBlock] = {}
        for idx in indices:
            path = f"{prefix}blocks.{idx}"
            block = model.get_submodule(path)
            adapters[path] = AdapterBlock(
                base_layer=block,
                num_heads=self._num_heads(block, target),
                unfreeze=self.config.unfreeze,
                hidden_dim=self._rank_for_layer(idx),
            )
        self._build_aux_modules(target)
        for path, adapter in adapters.items():
            model.set_submodule(path, adapter)
        self.layers.update(adapters)

        if self.config.shared and len(indices) > 1:
            self._share_hr_qkv()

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
        # Created like the HR projection: backbone device, half precision upcast to float32.
        reference = next(target.parameters(), None)
        factory = {} if reference is None else adapter_factory_kwargs(reference)

        if self.config.t_map == "low_rank":
            d = self.config.t_map_dim
            t_map: nn.Module = nn.Sequential(
                nn.Linear(embed_dim, d, **factory),
                nn.ReLU(),
                nn.Linear(d, d, **factory),
                nn.ReLU(),
                nn.Linear(d, d, **factory),
                nn.ReLU(),
                nn.Linear(d, d, **factory),
                nn.ReLU(),
                nn.Linear(d, embed_dim, **factory),
            )
        else:
            t_map = nn.Identity()
        self.aux["t_map"] = t_map

        if self.config.hr_cls_token and getattr(target, "cls_token", None) is not None:
            hr_cls = target.cls_token.detach().to(**adapter_factory_kwargs(target.cls_token), copy=True)
            self.aux["hr_cls"] = nn.ParameterDict({"hr_cls_token": nn.Parameter(hr_cls)})

    # ------------------------------------------------------------------ helpers exposed to caller

    def preprocess_hr(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        """Pre-transform the HR stream and rescale it to match the LR norm.

        Applies ``T_map`` to the HR embedding, then rescales each token so the HR
        norm equals the LR norm. Callers must invoke this before the block loop:
        the per-block deflection (Eq. 12) assumes both streams enter at a
        comparable scale.
        """
        t_map = self.aux["t_map"]
        # Adapter input in the adapter's dtype, output back in the stream's (as PEFT's layers).
        weight = next(t_map.parameters(), hr_embedding)
        hr = t_map(hr_embedding.to(weight.dtype)).to(hr_embedding.dtype)
        if torch.isnan(hr).any():
            msg = "NaN in HR embedding after T_map."
            raise ValueError(msg)
        hr_norm = torch.linalg.norm(hr, dim=-1, keepdim=True)
        lr_norm = torch.linalg.norm(lr_embedding, dim=-1, keepdim=True)
        return hr / hr_norm * lr_norm

    def hr_cls_token(self) -> nn.Parameter | None:
        """Return the trainable HR CLS parameter, or None if unallocated."""
        return self.aux["hr_cls"]["hr_cls_token"] if "hr_cls" in self.aux else None

    # ------------------------------------------------------------------ resolution

    @staticmethod
    def _resolve_backbone(model: nn.Module) -> tuple[str, nn.Module]:
        """``(path prefix, module)`` of the module holding ``blocks``."""
        if hasattr(model, "blocks"):
            return "", model
        if hasattr(model, "backbone") and hasattr(model.backbone, "blocks"):
            return "backbone.", model.backbone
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

    def _share_hr_qkv(self) -> None:
        """Tie the HR projection across adapted blocks to one shared module.

        Sharing the whole ``hr_qkv`` module works whether it is a ``Linear``
        (full rank) or a ``Sequential`` (low rank); ``adapter_parameters``
        yields the tied parameters once.
        """
        first, *rest = (layer.attn for layer in self.layers.values())
        for attn in rest:
            attn.hr_qkv = first.hr_qkv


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
