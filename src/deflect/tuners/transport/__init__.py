"""Transport (DEFLECT) tuner.

Implements the dual-stream cross-attention method from
"Parameter-Efficient Adaptation of Geospatial Foundation Models through
Embedding Deflection" (arXiv:2503.09493, ``github.com/VMarsocci/DEFLECT``).

Self-registers on import so ``get_deflect_model`` can dispatch to it.
"""

from ...mapping import register_deflect_method
from .config import TransportConfig
from .layer import AdapterBlock, UntangledAttention
from .model import TransportModel

register_deflect_method("TRANSPORT", TransportConfig, TransportModel)

__all__ = ["AdapterBlock", "TransportConfig", "TransportModel", "UntangledAttention"]
