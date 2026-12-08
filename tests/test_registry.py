"""Method registry behavior and ``get_deflect_model`` dispatch.

Inspired by PEFT's ``tests/test_custom_models.py`` (``get_peft_model`` dispatch)
and ``tests/test_low_level_api.py`` (registry inspection).
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

torch = pytest.importorskip("torch")

from deflect import DeflectConfig, DeflectType, TaskType, TransportConfig, get_deflect_model
from deflect.deflect_model import DeflectModel, DeflectModelForDetection
from deflect.mapping import (
    DEFLECT_TYPE_TO_CONFIG_MAPPING,
    DEFLECT_TYPE_TO_TUNER_MAPPING,
    MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING,
    register_deflect_method,
)
from deflect.tuners.tuners_utils import BaseTuner


def test_transport_registered_in_both_dicts() -> None:
    """``register_deflect_method`` must populate both config and tuner mappings."""
    from deflect.tuners.transport.model import TransportModel

    assert DEFLECT_TYPE_TO_CONFIG_MAPPING["TRANSPORT"] is TransportConfig
    assert DEFLECT_TYPE_TO_TUNER_MAPPING["TRANSPORT"] is TransportModel


def test_detection_task_registered() -> None:
    assert MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING["DETECTION"] is DeflectModelForDetection


def test_deflect_type_constant_exists() -> None:
    assert DeflectType.TRANSPORT == "TRANSPORT"


def test_task_type_constants_exist() -> None:
    assert TaskType.DETECTION == "DETECTION"
    assert TaskType.FEATURE_EXTRACTION == "FEATURE_EXTRACTION"


def test_register_deflect_method_writes_both_dicts() -> None:
    """``register_deflect_method`` registers in both config and tuner dicts."""

    @dataclass
    class _DummyConfig(DeflectConfig):
        deflect_type: str = "DUMMY_REG"

    class _DummyTuner(BaseTuner):
        def _inject(self) -> None: ...
        def remove(self) -> None: ...

    register_deflect_method("DUMMY_REG", _DummyConfig, _DummyTuner)
    try:
        assert DEFLECT_TYPE_TO_CONFIG_MAPPING["DUMMY_REG"] is _DummyConfig
        assert DEFLECT_TYPE_TO_TUNER_MAPPING["DUMMY_REG"] is _DummyTuner
    finally:
        DEFLECT_TYPE_TO_CONFIG_MAPPING.pop("DUMMY_REG", None)
        DEFLECT_TYPE_TO_TUNER_MAPPING.pop("DUMMY_REG", None)


def test_register_deflect_method_overwrites_on_duplicate() -> None:
    """Re-registering the same name overwrites; mirrors PEFT's plain-dict behavior."""

    @dataclass
    class _Cfg1(DeflectConfig):
        deflect_type: str = "DUMMY_OW"

    @dataclass
    class _Cfg2(DeflectConfig):
        deflect_type: str = "DUMMY_OW"

    class _Tuner(BaseTuner):
        def _inject(self) -> None: ...
        def remove(self) -> None: ...

    register_deflect_method("DUMMY_OW", _Cfg1, _Tuner)
    register_deflect_method("DUMMY_OW", _Cfg2, _Tuner)
    try:
        assert DEFLECT_TYPE_TO_CONFIG_MAPPING["DUMMY_OW"] is _Cfg2
    finally:
        DEFLECT_TYPE_TO_CONFIG_MAPPING.pop("DUMMY_OW", None)
        DEFLECT_TYPE_TO_TUNER_MAPPING.pop("DUMMY_OW", None)


def test_get_deflect_model_returns_base_class_without_task(vit) -> None:
    cfg = TransportConfig(target_blocks=[0])
    wrapped = get_deflect_model(vit, cfg)
    assert type(wrapped) is DeflectModel


def test_get_deflect_model_dispatches_on_task_type(vit) -> None:
    cfg = TransportConfig(target_blocks=[0], task_type="DETECTION")
    wrapped = get_deflect_model(vit, cfg)
    assert isinstance(wrapped, DeflectModelForDetection)


def test_unknown_task_type_raises_in_post_init() -> None:
    """An unregistered ``task_type`` is rejected at config construction (typo-safety)."""
    with pytest.raises(ValueError, match="Unknown task_type"):
        TransportConfig(target_blocks=[0], task_type="NOT_A_TASK")


def test_none_task_type_falls_back_to_base(vit) -> None:
    """``task_type=None`` (the default) yields the plain ``DeflectModel`` wrapper."""
    cfg = TransportConfig(target_blocks=[0])
    wrapped = get_deflect_model(vit, cfg)
    assert type(wrapped) is DeflectModel


def test_get_deflect_model_sets_base_model_name(vit) -> None:
    """``get_deflect_model`` records the model class name when ``base_model_name_or_path`` is None."""
    cfg = TransportConfig(target_blocks=[0])
    assert cfg.base_model_name_or_path is None
    get_deflect_model(vit, cfg)
    assert cfg.base_model_name_or_path is not None


def test_get_deflect_model_unknown_deflect_type_raises(vit) -> None:
    """``deflect_type=None`` is not in the registry → ``add_adapter`` raises."""
    cfg = DeflectConfig()  # deflect_type=None, not in registry
    with pytest.raises(ValueError, match="Unknown deflect_type"):
        get_deflect_model(vit, cfg)


def test_model_type_mapping_dispatch_empty_string() -> None:
    """Empty task_type string falls back to base ``DeflectModel``."""
    cls = MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING.get("", DeflectModel)
    assert cls is DeflectModel


# ---------------------------------------------------------------------- helpers added in PEFT-parity pass


def test_get_deflect_config_dict_to_config() -> None:
    """``get_deflect_config`` dispatches a raw dict to the right typed config."""
    from deflect import get_deflect_config

    cfg = get_deflect_config({"deflect_type": "TRANSPORT", "target_blocks": [0, 2], "hidden_dim": 4})
    assert isinstance(cfg, TransportConfig)
    assert cfg.target_blocks == [0, 2]
    assert cfg.hidden_dim == 4


def test_inject_adapter_in_model_skips_wrapper(vit) -> None:
    """``inject_adapter_in_model`` mutates the base model in place without a wrapper."""
    from deflect import inject_adapter_in_model
    from deflect.tuners.transport.layer import AdapterBlock

    cfg = TransportConfig(target_blocks=[0])
    returned = inject_adapter_in_model(cfg, vit)
    assert returned is vit
    assert isinstance(vit.blocks[0], AdapterBlock)


def test_inject_adapter_in_model_unknown_type_raises(vit) -> None:
    from deflect import inject_adapter_in_model

    with pytest.raises(ValueError, match="Unknown deflect_type"):
        inject_adapter_in_model(DeflectConfig(), vit)


def test_unknown_deflect_type_error_lists_registered_methods(vit) -> None:
    """Every entry point resolves the tuner through one lookup with one error message."""
    from deflect.mapping import create_tuner

    with pytest.raises(ValueError, match=r"Registered: \[.*'TRANSPORT'.*\]"):
        create_tuner(DeflectConfig(deflect_type="NOPE"), vit, "default")
