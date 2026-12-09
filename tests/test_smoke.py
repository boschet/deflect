"""Smoke test for package wiring: every name in ``deflect.__all__`` is importable."""

from __future__ import annotations

import deflect


def test_public_api_exported() -> None:
    for name in deflect.__all__:
        assert hasattr(deflect, name), f"deflect.{name} missing"
