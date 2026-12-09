"""Packaging metadata: the declared dependency floor matches what the code needs."""

from __future__ import annotations

import tomllib
from pathlib import Path

from torch import nn

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def test_torch_floor_is_the_lowest_version_checked_to_have_set_submodule() -> None:
    """Tuners swap layers in with ``nn.Module.set_submodule``; 2.9 is the lowest torch
    checked to provide it, and the requirement must keep that floor."""
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    assert [dep for dep in dependencies if dep.startswith("torch")] == ["torch>=2.9"]
    assert callable(nn.Module.set_submodule)
