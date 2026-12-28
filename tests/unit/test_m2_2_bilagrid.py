"""Unit & math tests for BilateralGridAppearance (M2.2.P2)."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from d2m.gs.bilagrid import (
    BilateralGridAppearance,
    parse_bilagrid_shape,
    select_auto_bilagrid_shape,
)


def test_shape_parsing_and_auto_sizing() -> None:
    assert parse_bilagrid_shape("16x16x8") == (16, 16, 8)
    assert parse_bilagrid_shape("8*8*6") == (8, 8, 6)
    assert select_auto_bilagrid_shape(500, "auto") == (16, 16, 8)
    assert select_auto_bilagrid_shape(3380, "auto") == (8, 8, 6)
    assert select_auto_bilagrid_shape(3380, "16x16x8") == (16, 16, 8)
    with pytest.raises(ValueError):
        parse_bilagrid_shape("2x2x2")


def test_exact_identity_init_and_zero_regs() -> None:
    bg = BilateralGridAppearance(num_keys=4, shape=(8, 8, 6))
    rgb = torch.rand(64, 64, 3)
    out = bg(rgb, key_idx=2)
    assert float((out - rgb).abs().max().item()) < 1e-6
    assert float(bg.tv_loss(key_idx=2).item()) == 0.0
    assert float(bg.identity_anchor_loss().item()) == 0.0


def test_spatially_varying_vignette_fit_and_grad_flow() -> None:
    torch.manual_seed(42)
    h, w = 48, 64
    base = torch.rand(h, w, 3).clamp(0.1, 0.9)
    # Dark-left / bright-right spatially varying gain + small offset.
    ramp = torch.linspace(0.55, 1.35, w).view(1, w, 1).expand(h, w, 3)
    target = (base * ramp + 0.04).clamp(0.0, 1.0)

    mse_before = float(F.mse_loss(base, target).item())
    psnr_before = -10.0 * torch.log10(torch.tensor(mse_before)).item()

    bg = BilateralGridAppearance(num_keys=2, shape=(8, 8, 6))
    opt = torch.optim.Adam(bg.parameters(), lr=0.05)

    for _ in range(120):
        opt.zero_grad()
        pred = bg(base, key_idx=0)
        loss = F.mse_loss(pred, target) + 0.02 * bg.tv_loss(key_idx=0) + 0.01 * bg.identity_anchor_loss()
        loss.backward()
        opt.step()

    assert bg.grids.grad is not None
    assert bool(torch.isfinite(bg.grids).all().item())
    with torch.no_grad():
        pred_after = bg(base, key_idx=0).clamp(0.0, 1.0)
        mse_after = float(F.mse_loss(pred_after, target).item())
        psnr_after = -10.0 * torch.log10(torch.tensor(max(mse_after, 1e-10))).item()

    assert (psnr_after - psnr_before) >= 10.0
    assert float(bg.tv_loss(key_idx=0).item()) > 0.0
    assert float(bg.identity_anchor_loss().item()) > 0.0

    # State round-trip
    st = bg.to_state(key_to_idx={(0, 0): 0, (1, 0): 1})
    bg2 = BilateralGridAppearance.from_state(st, device="cpu")
    assert float((bg2.grids - bg.grids).abs().max().item()) < 1e-6
