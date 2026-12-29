"""Shared pytest setup: tests marked ``cuda`` are skipped on machines without an NVIDIA GPU (such as CI)."""
from __future__ import annotations

import pytest
import torch


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="CUDA GPU required")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
