"""Config save/load, type dispatch, and field handling.

Inspired by PEFT's ``tests/test_config.py``: round-trip JSON, ignore-extra-keys
dispatch, dataclass defaults, and instantiation from dict.
"""

from __future__ import annotations

import json
from dataclasses import fields

import pytest

from deflect import DeflectConfig, TransportConfig
from deflect.config import CONFIG_NAME


def test_save_pretrained_writes_json(tmp_path) -> None:
    cfg = TransportConfig(target_blocks=[0, 1], hidden_dim=8)
    cfg.save_pretrained(tmp_path)
    assert (tmp_path / CONFIG_NAME).is_file()
    with (tmp_path / CONFIG_NAME).open() as f:
        data = json.load(f)
    assert data["deflect_type"] == "TRANSPORT"
    assert data["hidden_dim"] == 8


def test_from_pretrained_round_trip(tmp_path) -> None:
    cfg = TransportConfig(target_blocks="early", hidden_dim=4, shared=True, unfreeze=["norm2"])
    cfg.save_pretrained(tmp_path)
    loaded = TransportConfig.from_pretrained(tmp_path)
    assert loaded == cfg


def test_from_dict_dispatches_to_subclass() -> None:
    """``DeflectConfig.from_dict`` must dispatch on ``deflect_type`` to the registered subclass."""
    data = {"deflect_type": "TRANSPORT", "hidden_dim": 16, "shared": True}
    loaded = DeflectConfig.from_dict(data)
    assert isinstance(loaded, TransportConfig)
    assert loaded.hidden_dim == 16
    assert loaded.shared is True


def test_from_dict_ignores_unknown_fields() -> None:
    """Forward-compat: unknown keys are dropped, not propagated to ``__init__``."""
    data = {"deflect_type": "TRANSPORT", "hidden_dim": 4, "future_field_x": 123}
    loaded = DeflectConfig.from_dict(data)
    assert isinstance(loaded, TransportConfig)
    assert loaded.hidden_dim == 4


def test_from_dict_unknown_type_falls_back_to_base() -> None:
    """Unrecognized ``deflect_type`` should still produce a base config (no crash)."""
    data = {"deflect_type": "UNREGISTERED", "inference_mode": True}
    loaded = DeflectConfig.from_dict(data)
    assert type(loaded) is DeflectConfig
    assert loaded.inference_mode is True


def test_save_creates_missing_directory(tmp_path) -> None:
    nested = tmp_path / "a" / "b" / "c"
    cfg = TransportConfig(hidden_dim=2)
    cfg.save_pretrained(nested)
    assert (nested / CONFIG_NAME).is_file()


def test_from_pretrained_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        TransportConfig.from_pretrained(tmp_path)


def test_default_factory_fields_independent() -> None:
    """``unfreeze``, ``rank_pattern``, ``alpha_pattern`` must use default_factory (no shared mutable state)."""
    a = TransportConfig()
    b = TransportConfig()
    a.unfreeze.append("norm2")
    a.rank_pattern["x"] = 1
    a.alpha_pattern["x"] = 1.0
    assert b.unfreeze == []
    assert b.rank_pattern == {}
    assert b.alpha_pattern == {}


def test_to_dict_covers_all_fields() -> None:
    cfg = TransportConfig(hidden_dim=4)
    d = cfg.to_dict()
    field_names = {f.name for f in fields(TransportConfig)}
    assert set(d) == field_names


def test_transport_default_deflect_type() -> None:
    """Subclasses must override ``deflect_type`` for registry dispatch."""
    assert TransportConfig().deflect_type == "TRANSPORT"
    assert DeflectConfig().deflect_type is None


def test_transport_config_field_defaults() -> None:
    """Verify TransportConfig field defaults match the spec."""
    cfg = TransportConfig()
    assert cfg.hidden_dim is None
    assert cfg.shared is False
    assert cfg.unfreeze == []
    assert cfg.t_map is False
    assert cfg.t_map_dim == 64
    assert cfg.hr_cls_token is True


def test_modules_to_save_str_normalized_to_list() -> None:
    """``__post_init__`` must coerce a bare string to a one-element list."""
    cfg = TransportConfig()
    cfg.modules_to_save = "head"
    cfg.__post_init__()
    assert cfg.modules_to_save == ["head"]


def test_modules_to_save_list_unchanged() -> None:
    cfg = TransportConfig(modules_to_save=["head", "neck"])
    assert cfg.modules_to_save == ["head", "neck"]


def test_modules_to_save_none_stays_none() -> None:
    cfg = TransportConfig()
    assert cfg.modules_to_save is None


# ---------------------------------------------------------------------- PEFT-parity additions


def test_from_dict_warns_on_unknown_fields() -> None:
    """``from_dict`` must warn when the JSON has fields not in the dataclass."""
    import warnings

    data = {"deflect_type": "TRANSPORT", "target_blocks": [0], "future_field": 42}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        cfg = TransportConfig.from_dict(data)
    assert any("future_field" in str(x.message) for x in w)
    assert cfg.target_blocks == [0]


def test_post_init_normalizes_modules_to_save_str() -> None:
    """``modules_to_save: str`` is coerced to ``[str]``."""
    cfg = DeflectConfig(modules_to_save="head")
    assert cfg.modules_to_save == ["head"]


def test_post_init_rejects_unknown_task_type() -> None:
    with pytest.raises(ValueError, match="Unknown task_type"):
        DeflectConfig(task_type="unknown_task")
