"""Smoke test for package wiring: the public names are importable from ``deflect``."""

from __future__ import annotations

import deflect

# Pinned explicitly, so dropping one from both the import and ``__all__`` still fails.
_CORE_PUBLIC_NAMES = (
    "DeflectConfig",
    "DeflectModel",
    "DeflectModelForDetection",
    "TransportConfig",
    "TransportModel",
    "get_deflect_model",
)


def test_core_public_api_exported() -> None:
    for name in _CORE_PUBLIC_NAMES:
        assert name in deflect.__all__, f"{name} missing from deflect.__all__"
        assert hasattr(deflect, name), f"deflect.{name} missing"


def test_everything_in_all_is_importable() -> None:
    for name in deflect.__all__:
        assert hasattr(deflect, name), f"deflect.{name} missing"
