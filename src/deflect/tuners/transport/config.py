"""Config for the Transport (DEFLECT) tuner."""

from __future__ import annotations

from dataclasses import dataclass, field

from deflect.config import DeflectConfig
from deflect.constants import DeflectType


@dataclass
class TransportConfig(DeflectConfig):
    """Mirrors :class:`peft.LoraConfig` in shape; fields parameterize the DEFLECT method.

    The knobs map onto the method of arXiv:2503.09493: the HR projection rank
    (``hidden_dim``), weight sharing across adapted blocks (``shared``), the HR
    pre-transform (``t_map``), and the trainable HR CLS token (``hr_cls_token``).
    """

    deflect_type: str = DeflectType.TRANSPORT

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
