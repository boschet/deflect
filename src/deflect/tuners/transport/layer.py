"""TRANSPORT layer modules: ``UntangledAttention`` and ``AdapterBlock``.

Original implementation of the DEFLECT method's *untangled attention* (uAtt)
and the surrounding transformer block, written from the equations in
Thoreau, Marsocci & Derksen, *Parameter-Efficient Adaptation of Geospatial
Foundation Models through Embedding Deflection* (arXiv:2503.09493):

* **Eq. 10 (untangled attention scores).** The score between tokens i and j is
  ``(1/sqrt(d)) * (z_i Wq + x_i Wq') . (z_j Wk + x_j Wk')`` — the *sum* of the
  pretrained (LR / RGB-domain) and adapter (HR / spectral) query projections,
  dotted with the corresponding sum of key projections. We compute it in exactly
  that summed form (``q = lr_q + hr_q``, ``k = lr_k + hr_k``); expanding the dot
  product reproduces the paper's four RGB/spectral cross terms.
* **Eq. 9 (value mixing).** The attended value is the softmax-weighted sum of the
  combined value projection ``z_j Wv + x_j Wv'`` — i.e. ``v = lr_v + hr_v``.
* **Eq. 12 (deflection constraint).** Per token, the adapted displacement is
  rescaled so its L2 norm equals the norm of the displacement the *unmodified*
  attention would have produced (``AdapterBlock.forward_displacement``).

``AdapterBlock`` follows PEFT's tuner-layer pattern: it keeps the pretrained block
as its registered ``base_layer`` and owns only the trainable HR projection. The
pretrained weights therefore stay in the module tree (``.to()``, ``.double()``,
DDP and ``state_dict`` see them), the disabled path is the pretrained block
itself, and removing the adapter hands back the identical original module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from deflect.tuners.tuners_utils import BaseTunerLayer, adapter_factory_kwargs


class UntangledAttention(nn.Module):
    """The trainable HR projection and the two-stream attention of Eqs. 9-10.

    Owns only ``hr_qkv``. The frozen LR query/key/value projection and the output
    projection are those of the pretrained attention module passed to each call,
    so no pretrained weight is copied. ``hr_qkv`` is a single ``Linear`` at full
    rank, or a two-layer bottleneck ``Sequential`` when ``hidden_dim`` is given;
    it is created on the pretrained weights' device and dtype (half precision
    upcast to float32, see ``adapter_factory_kwargs``).
    """

    def __init__(self, base_attn: nn.Module, num_heads: int, hidden_dim: int | None) -> None:
        super().__init__()
        self.num_heads = num_heads
        weight = base_attn.qkv.weight
        embed_dim = weight.shape[1]
        self.head_dim = embed_dim // num_heads
        # Two-stream temperature. Because the query and key fed to the softmax are
        # each a *sum* of two projections (Eq. 10), the score variance is about
        # twice that of a single stream, so the 1/sqrt(d) factor uses 2*head_dim.
        self.scale = float(2 * self.head_dim) ** -0.5

        bias = base_attn.qkv.bias is not None
        factory = adapter_factory_kwargs(weight)
        if hidden_dim is None:
            self.hr_qkv: nn.Module = nn.Linear(embed_dim, embed_dim * 3, bias=bias, **factory)
        else:
            self.hr_qkv = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim, bias=bias, **factory),
                nn.Linear(hidden_dim, embed_dim * 3, bias=bias, **factory),
            )

    # -- shape helpers ----------------------------------------------------------

    def _project(self, qkv: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``x`` and split into per-head ``(q, k, v)``, each ``(batch, heads, tokens, head_dim)``."""
        q, k, v = qkv(x).chunk(3, dim=-1)
        return self._to_heads(q), self._to_heads(k), self._to_heads(v)

    def _to_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, tokens, embed) -> (batch, heads, tokens, head_dim)
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    @staticmethod
    def _merge_heads(x: torch.Tensor) -> torch.Tensor:
        # (batch, heads, tokens, head_dim) -> (batch, tokens, embed)
        return x.transpose(1, 2).flatten(2)

    def _attend(self, base_attn: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """``proj(softmax(scale * q k^T) v)`` at the two-stream temperature."""
        scores = (q @ k.transpose(-2, -1)) * self.scale
        return base_attn.proj(self._merge_heads(scores.softmax(dim=-1) @ v))

    # -- paths ------------------------------------------------------------------

    def forward_lr(self, lr_embedding: torch.Tensor, base_attn: nn.Module) -> torch.Tensor:
        """Attention on the LR stream alone, at the two-stream ``scale``.

        This is the reference displacement of Eq. 12: what the pretrained attention
        produces on the LR stream at the two-stream temperature, against which the
        deflected displacement is renormalized.
        """
        return self._attend(base_attn, *self._project(base_attn.qkv, lr_embedding))

    def forward(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor, base_attn: nn.Module) -> torch.Tensor:
        lr_q, lr_k, lr_v = self._project(base_attn.qkv, lr_embedding)
        # As PEFT's layers do: the adapter's input is cast to the adapter's dtype and
        # its output back to the base's (adapter weights are float32 in a half model).
        adapter_dtype = next(self.hr_qkv.parameters()).dtype
        hr_q, hr_k, hr_v = (t.to(lr_q.dtype) for t in self._project(self.hr_qkv, hr_embedding.to(adapter_dtype)))
        # Eq. 10: score from the summed query/key of both streams.
        # Eq. 9: attend over the summed value of both streams.
        return self._attend(base_attn, lr_q + hr_q, lr_k + hr_k, lr_v + hr_v)


class AdapterBlock(BaseTunerLayer):
    """A pretrained transformer block whose attention branch is deflected (Eqs. 9-12).

    The pretrained block is kept, frozen, as ``base_layer``; its norms, MLP,
    layer-scales and drop-paths are used as they are. The adapter owns the HR
    projection (``attn.hr_qkv``); ``unfreeze`` re-enables gradients on selected
    pretrained submodules, which are then trained and saved with the adapter.
    """

    # The adapter-owned weights are the HR projection only.
    adapter_layer_names = ("attn.hr_qkv",)

    # Pretrained submodules a caller may re-enable gradients on via ``unfreeze``.
    _UNFREEZABLE = frozenset({"norm2", "ls1", "ls2"})

    def __init__(self, base_layer: nn.Module, num_heads: int, unfreeze: list[str], hidden_dim: int | None) -> None:
        super().__init__(base_layer)
        self.trainable_base_names = tuple(sorted(self._UNFREEZABLE.intersection(unfreeze)))
        for name in self.trainable_base_names:
            base_layer.get_submodule(name).requires_grad_(True)
        self.attn = UntangledAttention(base_layer.attn, num_heads, hidden_dim)

    def forward_displacement(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        """Deflected displacement, renormalized per token to satisfy Eq. 12.

        The untangled-attention displacement is rescaled so its per-token L2 norm
        equals that of the reference (LR-only) displacement: the deflection keeps
        the *direction* the two streams agree on while preserving the magnitude the
        unmodified block would have moved each token by.

        Layer-scale and the rescale run before stochastic depth, which is applied
        once to the rescaled displacement, so the whole residual branch is kept or
        dropped as a unit and reference and deflected paths share one mask.
        ``F.normalize`` divides by ``max(‖deflected‖, eps)``, so a zero deflected
        displacement yields a zero (not NaN) displacement.
        """
        base = self.base_layer
        reference = base.ls1(self.attn.forward_lr(lr_embedding, base.attn))
        deflected = base.ls1(self.attn(lr_embedding, hr_embedding, base.attn))
        ref_norm = torch.linalg.norm(reference, dim=-1, keepdim=True)
        return base.drop_path1(F.normalize(deflected, dim=-1) * ref_norm)

    def forward(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor | None = None) -> torch.Tensor:
        base = self.base_layer
        if not self._enabled:
            # disable_adapter(): the pretrained block itself; HR is unused.
            return base(lr_embedding)
        if hr_embedding is None:
            msg = (
                "AdapterBlock received a single tensor while the adapter is enabled. "
                "TRANSPORT is a dual-stream method and cannot run from a single-tensor "
                "passthrough: drive the block loop with (lr, hr) embeddings (see "
                "TransportModel.preprocess_hr / hr_cls_token), or wrap the call in "
                "DeflectModel.disable_adapter() to run the unmodified base model."
            )
            raise RuntimeError(msg)
        # The HR stream enters the pretrained block in the LR stream's dtype (a float32
        # HR CLS token prepended by the caller promotes it).
        hr_embedding = hr_embedding.to(lr_embedding.dtype)
        x = lr_embedding + self.forward_displacement(base.norm1(lr_embedding), base.norm1(hr_embedding))
        return x + base.drop_path2(base.ls2(base.mlp(base.norm2(x))))
