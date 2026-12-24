"""Math & CUDA alignment tests for native gsplat fisheye vs M3 project_kb (Layer 2, M4.P1)."""
from __future__ import annotations

import math

import pytest
import torch

from d2m.gs.rasterizer import masked_photometric_loss, psnr_metric, render_fisheye, ssim_score
from d2m.pose.rig import project_kb


@pytest.mark.cuda
def test_gsplat_fisheye_matches_m3_project_kb_within_1px() -> None:
    device = torch.device("cuda:0")
    f, cx, cy = 231.57, 383.49, 383.47
    w, h = 768, 768
    pts = torch.tensor([[0.5, -0.3, 2.0], [-0.8, 0.6, 1.5], [1.2, 0.2, 1.0]], device=device, dtype=torch.float32)

    uv_kb, _, valid = project_kb(pts.double(), f, cx, cy, 0.0, 0.0)
    assert bool(valid.all())

    vm = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0)
    K = torch.tensor([[[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]]], device=device, dtype=torch.float32)

    for i in range(len(pts)):
        m = pts[i : i + 1].clone().requires_grad_(False)
        q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
        s = torch.tensor([[0.03, 0.03, 0.03]], device=device)
        o = torch.tensor([0.99], device=device)
        c = torch.tensor([[[1.0, 0.5, 0.2]]], device=device)
        rgb, alpha, depth, _meta = render_fisheye(m, q, s, o, c, vm, K, w, h, sh_degree=0, with_ut=False, render_mode="RGB+ED")
        assert depth is not None and alpha.shape == (h, w)
        yy, xx = torch.nonzero(alpha > 0.2, as_tuple=True)
        assert len(xx) > 0, f"Point {i} did not render!"
        cx_g = float(xx.float().mean().item())
        cy_g = float(yy.float().mean().item())
        err_px = math.hypot(cx_g - float(uv_kb[i, 0].item()), cy_g - float(uv_kb[i, 1].item()))
        assert err_px < 1.0, f"Point {i} mismatch: gsplat=({cx_g:.2f},{cy_g:.2f}) vs kb=({uv_kb[i,0]:.2f},{uv_kb[i,1]:.2f}) err={err_px:.2f}px"


@pytest.mark.cuda
def test_fisheye_render_autograd_and_losses_finite() -> None:
    device = torch.device("cuda:0")
    means = torch.tensor([[0.0, 0.0, 3.0], [0.4, -0.2, 2.5]], device=device, requires_grad=True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=device, requires_grad=True)
    scales = torch.full((2, 3), 0.1, device=device, requires_grad=True)
    opacities = torch.full((2,), 0.8, device=device, requires_grad=True)
    colors = torch.rand((2, 1, 3), device=device, requires_grad=True)
    vm = torch.eye(4, device=device).unsqueeze(0)
    K = torch.tensor([[[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]], device=device)

    rgb, _alpha, depth, _meta = render_fisheye(means, quats, scales, opacities, colors, vm, K, 128, 128, sh_degree=0)
    assert depth is not None
    gt = torch.zeros_like(rgb)
    mask = torch.ones((128, 128), dtype=torch.bool, device=device)
    loss, l1, ssim_v = masked_photometric_loss(rgb, gt, mask)
    loss.backward()
    for t in (means, quats, scales, opacities, colors):
        assert t.grad is not None and bool(torch.isfinite(t.grad).all())
    assert torch.isfinite(l1) and torch.isfinite(ssim_v)


@pytest.mark.math
def test_ssim_and_psnr_identity() -> None:
    img = torch.rand((64, 64, 3), dtype=torch.float32)
    assert float(ssim_score(img, img).item()) == pytest.approx(1.0, abs=1e-4)
    assert psnr_metric(img, img) >= 99.0
