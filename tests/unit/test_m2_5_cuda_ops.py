"""Parity & microbenchmark tests for clean-room d2m_cuda_ops (M2.5).

Written without executing per user request; run later when ready to benchmark:
    C:\\d2m_cache\\venv\\Scripts\\pytest.exe tests/unit/test_m2_5_cuda_ops.py -q
"""
from __future__ import annotations

import pytest
import torch

from d2m.cuda_ops import fused_sky_bilagrid, fused_ssim_map, load_cuda_ops, masked_adam_step
from d2m.gs.bilagrid import BilateralGridAppearance
from d2m.gs.rasterizer import ssim_score
from d2m.gs.skybox import DirectionalSkybox


def _require_cuda_ops() -> None:
    if not torch.cuda.is_available() or load_cuda_ops() is None:
        pytest.skip("d2m_cuda_ops unavailable on this host")


def test_fused_sky_bilagrid_forward_backward_parity() -> None:
    _require_cuda_ops()
    torch.manual_seed(0)
    h, w = 64, 80
    pred = torch.rand(h, w, 3, device="cuda", requires_grad=True)
    alpha = torch.rand(h, w, device="cuda", requires_grad=True)
    pred_ref = pred.detach().clone().requires_grad_(True)
    alpha_ref = alpha.detach().clone().requires_grad_(True)

    sb = DirectionalSkybox(res=16, init_rgb=(0.45, 0.68, 0.90)).cuda()
    bg = BilateralGridAppearance(num_keys=1, shape=(8, 8, 6)).cuda()
    with torch.no_grad():
        sb.logits.add_(torch.randn_like(sb.logits) * 0.3)
        bg.grids.add_(torch.randn_like(bg.grids) * 0.05)

    K = torch.tensor([[[40.0, 0.0, 40.0], [0.0, 40.0, 32.0], [0.0, 0.0, 1.0]]], device="cuda")
    R_w2c = torch.eye(3, device="cuda")
    vm = torch.eye(4, device="cuda").unsqueeze(0)
    rays = sb.compute_camera_rays_cam(K, w, h, camera_model="pinhole", device=torch.device("cuda"))

    out_cuda = fused_sky_bilagrid(
        pred, alpha, rays, R_w2c, sb.faces_rgb, bg.grids[0], horizon_mask=True
    )
    sky_ref = sb.sample_view(vm, K, w, h, camera_model="pinhole", horizon_mask=True)
    out_ref = bg(pred_ref + (1.0 - alpha_ref).unsqueeze(-1) * sky_ref, 0)

    assert float((out_cuda - out_ref).abs().max().item()) < 5e-3
    out_cuda.sum().backward()
    out_ref.sum().backward()
    assert pred.grad is not None and pred_ref.grad is not None
    assert float((pred.grad - pred_ref.grad).abs().max().item()) < 5e-3


def test_masked_adam_step_matches_torch_adam_on_visible_rows() -> None:
    _require_cuda_ops()
    torch.manual_seed(1)
    n = 1024
    p1 = torch.randn(n, 3, device="cuda", requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    g = torch.randn(n, 3, device="cuda")
    vis = torch.zeros(n, dtype=torch.bool, device="cuda")
    vis[::4] = True

    exp_avg = torch.zeros_like(p1)
    exp_avg_sq = torch.zeros_like(p1)
    masked_adam_step(p1, g, exp_avg, exp_avg_sq, vis, lr=1e-2, step_t=1)

    p2.grad = g.clone()
    opt = torch.optim.Adam([p2], lr=1e-2, eps=1e-15, betas=(0.9, 0.999))
    opt.step()

    assert float((p1[vis] - p2[vis]).abs().max().item()) < 1e-5
    assert float((p1[~vis] - p1.detach()[~vis]).abs().max().item()) == 0.0


def test_fused_ssim_forward_parity() -> None:
    _require_cuda_ops()
    torch.manual_seed(2)
    a = torch.rand(96, 128, 3, device="cuda")
    b = torch.rand(96, 128, 3, device="cuda")
    s_cuda = fused_ssim_map(a, b).mean()
    import os

    os.environ["D2M_DISABLE_CUDA_OPS"] = "1"
    try:
        s_ref = ssim_score(a, b, window_size=11)
    finally:
        os.environ.pop("D2M_DISABLE_CUDA_OPS", None)
    assert abs(float(s_cuda.item()) - float(s_ref.item())) < 5e-3
