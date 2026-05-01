"""Config for the Transport (DEFLECT) tuner."""

from __future__ import annotations

from dataclasses import dataclass, field

from ...config import DeflectConfig


@dataclass
class TransportConfig(DeflectConfig):
    """Mirrors :class:`peft.LoraConfig` in shape; fields match the DEFLECT paper.

    Fields follow ``VMarsocci/DEFLECT/adapters/adapters.py::TransportAdapter``.
    """

    deflect_type: str = "TRANSPORT"

    hidden_dim: int | None = field(
        default=None,
        metadata={"help": "Low-rank dim of the HR QKV. None = full-rank."},
    )
    shared: bool = field(
        default=False,
        metadata={"help": "Share HR QKV weights across adapted blocks."},
    )
    unfreeze: list[str] = field(
        default_factory=list,
        metadata={"help": "Per-block submodules to unfreeze: subset of {'norm2','ls1','ls2'}."},
    )
    t_map: str | bool = field(
        default=False,
        metadata={"help": "HR-embedding pre-transform: False (Identity) or 'low_rank' MLP."},
    )
    t_map_dim: int = 64
    hr_cls_token: bool = field(
        default=True,
        metadata={"help": "Allocate a trainable HR CLS token initialized from the backbone's CLS token."},
    )
    # Note: original DEFLECT exposes `hr_scale` but never reads it on the working
    # forward path (only in the buggy ``adapter_layers == [-1]`` branch). Omitted
    # here to avoid dead config knobs.
