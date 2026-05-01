"""Method/model registries + ``get_deflect_model`` entry point.

Mirrors :mod:`peft.mapping`:

* ``DEFLECT_TYPE_TO_CONFIG_MAPPING``    — analog of ``PEFT_TYPE_TO_CONFIG_MAPPING``
* ``DEFLECT_TYPE_TO_TUNER_MAPPING``     — analog of ``PEFT_TYPE_TO_TUNER_MAPPING``
* ``MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING`` — task-typed wrapper dispatch
* ``register_deflect_method`` decorator — extension point for new tuners
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import torch.nn as nn

    from .config import DeflectConfig
    from .deflect_model import DeflectModel
    from .tuners.tuners_utils import BaseTuner

DEFLECT_TYPE_TO_CONFIG_MAPPING: dict[str, type] = {}
DEFLECT_TYPE_TO_TUNER_MAPPING: dict[str, type] = {}
MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING: dict[str, type] = {}


def register_deflect_method(
    name: str,
    config_cls: type[DeflectConfig],
    tuner_cls: type[BaseTuner],
) -> None:
    """Register a new DEFLECT method (config + tuner pair).

    Mirrors PEFT's pattern of method-name → (config, tuner) lookup.
    """
    DEFLECT_TYPE_TO_CONFIG_MAPPING[name] = config_cls
    DEFLECT_TYPE_TO_TUNER_MAPPING[name] = tuner_cls


def register_task_model(task_type: str) -> Callable[[type[DeflectModel]], type[DeflectModel]]:
    """Decorator: bind a task-typed wrapper to a task name."""

    def _wrap(cls: type[DeflectModel]) -> type[DeflectModel]:
        MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING[task_type] = cls
        return cls

    return _wrap


def get_deflect_config(config_dict: dict) -> DeflectConfig:
    """Shorthand: dict → typed config. Mirrors :func:`peft.get_peft_config`."""
    from .config import DeflectConfig

    return DeflectConfig.from_dict(config_dict)


def inject_adapter_in_model(
    deflect_config: DeflectConfig,
    model: nn.Module,
    adapter_name: str = "default",
) -> nn.Module:
    """Low-level: attach an adapter to ``model`` without the wrapper.

    Mirrors :func:`peft.inject_adapter_in_model`. Returns the (mutated) model.
    Useful when the caller wants full control over training-loop integration.
    """
    if deflect_config.deflect_type not in DEFLECT_TYPE_TO_TUNER_MAPPING:
        msg = f"Unknown deflect_type {deflect_config.deflect_type!r}"
        raise ValueError(msg)
    tuner_cls = DEFLECT_TYPE_TO_TUNER_MAPPING[deflect_config.deflect_type]
    tuner_cls(model, deflect_config, adapter_name)
    return model


def get_deflect_model(
    model: nn.Module,
    deflect_config: DeflectConfig,
    adapter_name: str = "default",
) -> DeflectModel:
    """Wrap ``model`` with a DEFLECT adapter according to ``deflect_config``.

    Mirrors :func:`peft.get_peft_model`. Dispatches to a task-typed
    :class:`DeflectModel` subclass when ``deflect_config.task_type`` is set.
    Records ``base_model_name_or_path`` from the base model when not preset.
    """
    from .deflect_model import DeflectModel

    if deflect_config.base_model_name_or_path is None:
        name = getattr(model, "name_or_path", None) or type(model).__name__
        deflect_config.base_model_name_or_path = name

    cls = MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING.get(deflect_config.task_type or "", DeflectModel)
    return cls(model, deflect_config, adapter_name=adapter_name)
