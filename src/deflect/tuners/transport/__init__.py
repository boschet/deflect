"""Transport (DEFLECT) tuner.

An original implementation of the dual-stream cross-attention method described in
"Parameter-Efficient Adaptation of Geospatial Foundation Models through
Embedding Deflection" (arXiv:2503.09493).

Self-registers on import so ``get_deflect_model`` can dispatch to it.
"""

from deflect.constants import DeflectType
from deflect.mapping import register_deflect_method

from .config import TransportConfig
from .layer import AdapterBlock, UntangledAttention
from .model import TransportModel

register_deflect_method(DeflectType.TRANSPORT, TransportConfig, TransportModel)

__all__ = ["AdapterBlock", "TransportConfig", "TransportModel", "UntangledAttention"]
