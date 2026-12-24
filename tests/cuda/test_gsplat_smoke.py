"""CUDA & gsplat smoke tests (Layer 3, M0.P2.2)."""
from __future__ import annotations

import pytest

from d2m.check_env import (
    M0_SMOKE_VRAM_LIMIT_MB,
    check_gsplat_opacity_reset,
    run_gsplat_smoke_test,
)


@pytest.mark.cuda
def test_gsplat_opacity_reset_audit_clean() -> None:
    audit = check_gsplat_opacity_reset()
    assert audit["status"] in ("ok", "patched", "not_applicable"), f"Unexpected audit: {audit}"


@pytest.mark.cuda
def test_gsplat_forward_backward_smoke_under_budget() -> None:
    result = run_gsplat_smoke_test(limit_mb=M0_SMOKE_VRAM_LIMIT_MB)
    assert result["ok"] is True, f"Smoke test failed: {result}"
    assert result["grads_finite"] is True
    assert result["render_finite"] is True
    assert result["peak_vram_mb"] < M0_SMOKE_VRAM_LIMIT_MB
