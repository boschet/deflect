"""Smoke tests for package wiring (no torch model dependencies)."""

from __future__ import annotations

import deflect
from deflect.mapping import (
    DEFLECT_TYPE_TO_CONFIG_MAPPING,
    DEFLECT_TYPE_TO_TUNER_MAPPING,
    MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING,
)


def test_public_api_exported() -> None:
    for name in (
        "DeflectConfig",
        "DeflectModel",
        "DeflectModelForDetection",
        "TransportConfig",
        "TransportModel",
        "get_deflect_model",
    ):
        assert hasattr(deflect, name), f"deflect.{name} missing"


def test_transport_self_registers() -> None:
    assert "TRANSPORT" in DEFLECT_TYPE_TO_CONFIG_MAPPING
    assert "TRANSPORT" in DEFLECT_TYPE_TO_TUNER_MAPPING


def test_detection_task_registered() -> None:
    assert "DETECTION" in MODEL_TYPE_TO_DEFLECT_MODEL_MAPPING


def test_transport_config_roundtrip(tmp_path) -> None:
    cfg = deflect.TransportConfig(target_blocks=[0, 1], hidden_dim=8)
    cfg.save_pretrained(tmp_path)
    loaded = deflect.TransportConfig.from_pretrained(tmp_path)
    assert loaded.deflect_type == "TRANSPORT"
    assert loaded.target_blocks == [0, 1]
    assert loaded.hidden_dim == 8
