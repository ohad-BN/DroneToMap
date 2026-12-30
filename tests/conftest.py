"""Shared pytest setup: what a computer without an NVIDIA GPU (such as CI) cannot run is skipped."""
from __future__ import annotations

import pytest
import torch


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector: pytest.Collector):
    """Computers without NVIDIA have no gsplat: skip the files that test the Python trainer built on it."""
    report = yield
    if report.outcome == "failed" and "No module named 'gsplat'" in str(report.longrepr):
        report.outcome = "skipped"
        report.longrepr = (str(collector.path), 0, "Skipped: needs gsplat, which needs an NVIDIA card")
    return report


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="CUDA GPU required")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)
