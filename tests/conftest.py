"""Shared fixtures for deflect tests. The doubles they build live in ``helpers.py``."""

from __future__ import annotations

import pytest
import torch
from helpers import FakeDetector, FakeViT, FakeViTWithCls


@pytest.fixture
def vit() -> FakeViT:
    torch.manual_seed(0)
    return FakeViT()


@pytest.fixture
def vit_with_cls() -> FakeViTWithCls:
    torch.manual_seed(0)
    return FakeViTWithCls()


@pytest.fixture
def deep_vit() -> FakeViT:
    """8-block ViT for testing strategy keywords (early/middle/late)."""
    torch.manual_seed(0)
    return FakeViT(depth=8)


@pytest.fixture
def detector() -> FakeDetector:
    torch.manual_seed(0)
    return FakeDetector()
