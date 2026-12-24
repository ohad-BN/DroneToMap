"""Unit tests for d2m.vram (M0.P1.2)."""
from __future__ import annotations

import pytest

from d2m.vram import (
    HARD_VRAM_LIMIT_MB,
    VRAMBudgetExceededError,
    VRAMTracker,
    release_cuda_cache,
    vram_snapshot,
)


@pytest.mark.unit
def test_hard_vram_limit_constant() -> None:
    assert HARD_VRAM_LIMIT_MB == 7200.0


@pytest.mark.unit
def test_vram_snapshot_has_expected_keys() -> None:
    snap = vram_snapshot()
    for key in ("cuda_available", "device", "device_name", "allocated_mb", "reserved_mb", "total_mb", "free_mb"):
        assert key in snap
    assert snap["allocated_mb"] >= 0.0
    assert snap["total_mb"] >= 0.0


@pytest.mark.unit
def test_vram_tracker_context_and_to_dict() -> None:
    with VRAMTracker(limit_mb=HARD_VRAM_LIMIT_MB, label="unit-smoke") as tracker:
        _ = [i * i for i in range(100)]
    data = tracker.to_dict()
    assert data["label"] == "unit-smoke"
    assert data["limit_mb"] == HARD_VRAM_LIMIT_MB
    assert data["under_budget"] is True
    assert data["peak_allocated_mb"] >= 0.0


@pytest.mark.unit
def test_vram_tracker_assert_under_budget_raises_when_exceeded() -> None:
    tracker = VRAMTracker(limit_mb=100.0, label="over-budget")
    tracker.peak_allocated_mb = 250.5
    with pytest.raises(VRAMBudgetExceededError, match="over-budget"):
        tracker.assert_under_budget()


@pytest.mark.unit
def test_vram_tracker_enforce_triggers_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("d2m.vram._import_torch", lambda: None)
    tracker = VRAMTracker(limit_mb=10.0, enforce=True, label="enforced")
    tracker.peak_allocated_mb = 50.0
    with pytest.raises(VRAMBudgetExceededError, match="enforced"):
        with tracker:
            pass


@pytest.mark.unit
def test_release_cuda_cache_is_safe() -> None:
    release_cuda_cache()
