"""Packaging metadata: the declared dependency floor matches what the code needs."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from torch import nn

PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def _requirement(name: str) -> Requirement:
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    return next(req for req in map(Requirement, dependencies) if req.name == name)


def test_torch_floor_is_the_lowest_version_verified_to_have_set_submodule() -> None:
    """Tuners swap layers in with ``nn.Module.set_submodule``; 2.9 is the lowest torch
    verified to provide it, so the requirement must not admit anything older."""
    specifier = _requirement("torch").specifier
    assert not specifier.contains("2.8.1")
    assert specifier.contains("2.9.0")
    assert callable(nn.Module.set_submodule)
