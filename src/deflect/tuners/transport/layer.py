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

Only the HR (spectral) query/key/value projection is trainable; the LR
projection and output projection are copied frozen from the pretrained block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..tuners_utils import BaseTunerLayer


class UntangledAttention(nn.Module):
    """Two-stream attention mixing a frozen LR stream with a trainable HR stream.

    The LR query/key/value projection (``lr_qkv``) and the output projection
    (``proj``) are frozen copies of the pretrained block's weights; the HR
    projection (``hr_qkv``) carries the adaptation. ``hr_qkv`` is a single
    ``Linear`` at full rank, or a two-layer bottleneck ``Sequential`` when
    ``hidden_dim`` is given.
    """

    def __init__(self, pretrained_attn: nn.Module, num_heads: int, hidden_dim: int | None) -> None:
        super().__init__()
        self.num_heads = num_heads
        embed_dim = pretrained_attn.qkv.weight.shape[1]
        self.head_dim = embed_dim // num_heads

        # Two-stream temperature. Because the query and key fed to the softmax are
        # each a *sum* of two projections (Eq. 10), the score variance is about
        # twice that of a single stream, so the 1/sqrt(d) factor uses 2*head_dim.
        self.scale = float(2 * self.head_dim) ** -0.5
        # Single-stream temperature of the unmodified block. Used only by the
        # disabled path (:meth:`forward_base`) to reproduce the pretrained block
        # bit-for-bit; the enabled two-stream path always uses ``self.scale``.
        self.base_scale = float(getattr(pretrained_attn, "scale", self.head_dim**-0.5))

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

        # Adopt and freeze the pretrained LR projection and output projection.
        self._adopt_frozen(self.lr_qkv, pretrained_attn.qkv)
        self._adopt_frozen(self.proj, pretrained_attn.proj)

    @staticmethod
    def _adopt_frozen(dst: nn.Linear, src: nn.Linear) -> None:
        """Copy ``src``'s weights into ``dst`` and freeze them in place."""
        dst.weight.data = src.weight.data
        dst.weight.requires_grad = False
        if src.bias is not None:
            dst.bias.data = src.bias.data
            dst.bias.requires_grad = False

    # -- shape helpers ----------------------------------------------------------

    def _project(self, qkv: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``x`` and split into per-head ``(q, k, v)``.

        Each output is ``(batch, heads, tokens, head_dim)``.
        """
        q, k, v = qkv(x).chunk(3, dim=-1)
        return self._to_heads(q), self._to_heads(k), self._to_heads(v)

    def _to_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, tokens, embed) -> (batch, heads, tokens, head_dim)
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(1, 2)

    @staticmethod
    def _merge_heads(x: torch.Tensor) -> torch.Tensor:
        # (batch, heads, tokens, head_dim) -> (batch, tokens, embed)
        return x.transpose(1, 2).flatten(2)

    @staticmethod
    def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """Scaled-dot-product attention: ``softmax(scale * q k^T) v``."""
        scores = (q @ k.transpose(-2, -1)) * scale
        return scores.softmax(dim=-1) @ v

    # -- single-stream paths (the unmodified attention) -------------------------

    def forward_lr(self, lr_embedding: torch.Tensor) -> torch.Tensor:
        """Standard attention on the LR stream at the two-stream ``scale``.

        This is the reference displacement of Eq. 12: it answers "what would the
        pretrained attention produce on the LR stream alone (at the two-stream
        temperature)?", against which the deflected displacement is renormalized.
        """
        q, k, v = self._project(self.lr_qkv, lr_embedding)
        return self.proj(self._merge_heads(self._attend(q, k, v, self.scale)))

    def forward_base(self, lr_embedding: torch.Tensor) -> torch.Tensor:
        """The unmodified pretrained attention (LR stream, base temperature).

        Runs the frozen ``lr_qkv``/``proj`` at ``base_scale`` so the output is
        identical to the original block — the disabled-adapter path.
        """
        q, k, v = self._project(self.lr_qkv, lr_embedding)
        return self.proj(self._merge_heads(self._attend(q, k, v, self.base_scale)))

    # -- two-stream path (untangled attention, Eqs. 9-10) -----------------------

    def forward(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        lr_q, lr_k, lr_v = self._project(self.lr_qkv, lr_embedding)
        hr_q, hr_k, hr_v = self._project(self.hr_qkv, hr_embedding)
        # Eq. 10: score from the summed query/key of both streams.
        # Eq. 9: attend over the summed value of both streams.
        attended = self._attend(lr_q + hr_q, lr_k + hr_k, lr_v + hr_v, self.scale)
        return self.proj(self._merge_heads(attended))


class AdapterBlock(BaseTunerLayer):
    """A transformer block whose attention is replaced by ``UntangledAttention``.

    Norms, MLP, layer-scales and drop-paths are borrowed (frozen) from the
    pretrained block; only the HR projection is trainable by default, with
    ``unfreeze`` optionally re-enabling gradients on borrowed submodules.
    """

    # The adapter-owned weights are the HR projection only. ``attn.lr_qkv`` and
    # ``attn.proj`` are frozen copies of the base block, so naming the whole
    # ``attn`` here would bundle redundant base weights into every checkpoint and
    # could overwrite a different base model on load. Borrowed submodules made
    # trainable via ``unfreeze`` are still captured through the requires_grad
    # branch of ``_filter_adapter_state``.
    adapter_layer_names = ("attn.hr_qkv",)

    # Borrowed submodules a caller may re-enable gradients on via ``unfreeze``.
    _UNFREEZABLE = frozenset({"norm2", "ls1", "ls2"})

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
        for name in self._UNFREEZABLE.intersection(unfreeze):
            getattr(self, name).requires_grad_(True)

        self.attn = UntangledAttention(pretrained_block.attn, num_heads, hidden_dim)

    def _residual(self, displacement: torch.Tensor) -> torch.Tensor:
        """Apply the post-attention layer-scale and drop-path to a displacement."""
        return self.drop_path1(self.ls1(displacement))

    def forward_lr_displacement(self, lr_embedding: torch.Tensor) -> torch.Tensor:
        """Reference displacement of Eq. 12 (LR stream through unmodified attention)."""
        return self._residual(self.attn.forward_lr(lr_embedding))

    def forward_displacement(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor) -> torch.Tensor:
        """Deflected displacement, renormalized per token to satisfy Eq. 12.

        The untangled-attention displacement is rescaled so its per-token L2 norm
        equals that of the reference (LR-only) displacement — the deflection keeps
        the *direction* the two streams agree on while preserving the magnitude the
        unmodified block would have moved each token by.

        Layer-scale and the Eq. 12 rescale run *before* stochastic depth, which is
        then applied once to the final displacement so the whole residual branch is
        kept or dropped as a unit. Applying ``drop_path1`` inside the reference and
        deflected paths separately (the old behaviour) drew two independent masks:
        a token surviving in only one path gave a zero-norm reference or a 0/0
        division (NaN). ``F.normalize`` divides by ``max(‖deflected‖, eps)``, so a
        genuinely zero deflected displacement yields a zero (not NaN) displacement.
        """
        reference = self.ls1(self.attn.forward_lr(lr_embedding))
        deflected = self.ls1(self.attn(lr_embedding, hr_embedding))
        ref_norm = torch.linalg.norm(reference, dim=-1, keepdim=True)
        rescaled = F.normalize(deflected, dim=-1) * ref_norm
        return self.drop_path1(rescaled)

    def forward_base(self, lr_embedding: torch.Tensor) -> torch.Tensor:
        """The unmodified pretrained block on the LR stream (HR ignored).

        Every submodule is the pretrained one and ``attn.forward_base`` runs the
        frozen projections at the base temperature, so the output matches what
        ``tuner.remove()`` restores — PEFT's ``disable_adapter`` contract.
        """
        x = lr_embedding + self._residual(self.attn.forward_base(self.norm1(lr_embedding)))
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))

    def forward(self, lr_embedding: torch.Tensor, hr_embedding: torch.Tensor | None = None) -> torch.Tensor:
        if not self._enabled:
            # disable_adapter(): behave as the unmodified base block; HR is unused.
            return self.forward_base(lr_embedding)
        if hr_embedding is None:
            msg = (
                "AdapterBlock received a single tensor while the adapter is enabled. "
                "TRANSPORT is a dual-stream method and cannot run from a single-tensor "
                "passthrough: drive the block loop with (lr, hr) embeddings (see "
                "TransportModel.preprocess_hr / hr_cls_token), or wrap the call in "
                "DeflectModel.disable_adapter() to run the unmodified base model."
            )
            raise RuntimeError(msg)

        shortcut = lr_embedding
        lr_embedding = self.norm1(lr_embedding)
        hr_embedding = self.norm1(hr_embedding)

        x = shortcut + self.forward_displacement(lr_embedding, hr_embedding)
        return x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
