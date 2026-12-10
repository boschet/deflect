"""Method/model registries + ``get_deflect_model`` entry point.

Mirrors :mod:`peft.mapping`:

* ``DEFLECT_TYPE_TO_CONFIG_MAPPING``    — analog of ``PEFT_TYPE_TO_CONFIG_MAPPING``
* ``DEFLECT_TYPE_TO_TUNER_MAPPING``     — analog of ``PEFT_TYPE_TO_TUNER_MAPPING``
* ``MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING`` — task-typed wrapper dispatch
* ``register_deflect_method`` — extension point for new tuners (called once per method)
* ``register_task_model`` decorator — binds a task-typed wrapper to a task name
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .config import DeflectConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn

    from .deflect_model import DeflectModel
    from .tuners.tuners_utils import BaseTuner

DEFLECT_TYPE_TO_CONFIG_MAPPING: dict[str, type[DeflectConfig]] = {}
DEFLECT_TYPE_TO_TUNER_MAPPING: dict[str, type[BaseTuner]] = {}
MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING: dict[str, type[DeflectModel]] = {}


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
    return DeflectConfig.from_dict(config_dict)


def tuner_cls_for(deflect_config: DeflectConfig) -> type[BaseTuner]:
    """The registered tuner class for ``deflect_config.deflect_type``.

    The single place a ``deflect_type`` is resolved, so every entry point fails the
    same way on an unregistered type.
    """
    tuner_cls = DEFLECT_TYPE_TO_TUNER_MAPPING.get(deflect_config.deflect_type or "")
    if tuner_cls is None:
        msg = (
            f"Unknown deflect_type {deflect_config.deflect_type!r}. Registered: {sorted(DEFLECT_TYPE_TO_TUNER_MAPPING)}"
        )
        raise ValueError(msg)
    return tuner_cls


def create_tuner(deflect_config: DeflectConfig, model: nn.Module, adapter_name: str) -> BaseTuner:
    """Build the registered tuner for ``deflect_config.deflect_type``, injecting it into ``model``."""
    return tuner_cls_for(deflect_config)(model, deflect_config, adapter_name)


def wrapper_cls_for(deflect_config: DeflectConfig, default: type[DeflectModel]) -> type[DeflectModel]:
    """The task-typed wrapper registered for ``deflect_config.task_type``, else ``default``."""
    return MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING.get(deflect_config.task_type or "", default)


def inject_adapter_in_model(
    deflect_config: DeflectConfig,
    model: nn.Module,
    adapter_name: str = "default",
) -> nn.Module:
    """Low-level: attach an adapter to ``model`` without the wrapper.

    Mirrors :func:`peft.inject_adapter_in_model`. Returns the (mutated) model.
    Useful when the caller wants full control over training-loop integration.

    Only the swapped-in layers end up in ``model``. A tuner's auxiliary modules
    and caller helpers (for TRANSPORT: ``T_map``, the HR CLS token,
    ``preprocess_hr``, ``hr_cls_token``) live on the tuner, which this function
    does not return; use :func:`get_deflect_model` and ``model.tuners[name]`` for
    those.
    """
    create_tuner(deflect_config, model, adapter_name)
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
    from .deflect_model import DeflectModel  # noqa: PLC0415 - deflect_model imports mapping (cycle)

    if deflect_config.base_model_name_or_path is None:
        name = getattr(model, "name_or_path", None) or type(model).__name__
        deflect_config.base_model_name_or_path = name

    return wrapper_cls_for(deflect_config, DeflectModel)(model, deflect_config, adapter_name=adapter_name)
