"""DEFLECT: activation-space parameter-efficient adaptation.

Mirrors PEFT's API surface so DEFLECT methods feel native alongside LoRA et al.
Lives next to ``peft`` in user code; does NOT extend or fork PEFT.

Public API (mirrors :mod:`peft`):

    from deflect import get_deflect_model, DeflectConfig, TransportConfig

    model = get_deflect_model(base_model, TransportConfig(...))
    model.print_trainable_parameters()
"""

from .__about__ import __version__
from .config import DeflectConfig
from .constants import DeflectType, TaskType
from .deflect_model import DeflectModel, DeflectModelForDetection
from .mapping import (
    DEFLECT_TYPE_TO_CONFIG_MAPPING,
    DEFLECT_TYPE_TO_TUNER_MAPPING,
    MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING,
    get_deflect_config,
    get_deflect_model,
    inject_adapter_in_model,
    register_deflect_method,
)
from .tuners import BaseTuner, BaseTunerLayer, TransportConfig, TransportModel
from .utils import (
    cast_mixed_precision_params,
    get_deflect_model_state_dict,
    load_deflect_weights,
    prepare_model_for_deflect_training,
    set_deflect_model_state_dict,
)

__all__ = [
    "DEFLECT_TYPE_TO_CONFIG_MAPPING",
    "DEFLECT_TYPE_TO_TUNER_MAPPING",
    "MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING",
    "BaseTuner",
    "BaseTunerLayer",
    "DeflectConfig",
    "DeflectModel",
    "DeflectModelForDetection",
    "DeflectType",
    "TaskType",
    "TransportConfig",
    "TransportModel",
    "__version__",
    "cast_mixed_precision_params",
    "get_deflect_config",
    "get_deflect_model",
    "get_deflect_model_state_dict",
    "inject_adapter_in_model",
    "load_deflect_weights",
    "prepare_model_for_deflect_training",
    "register_deflect_method",
    "set_deflect_model_state_dict",
]
