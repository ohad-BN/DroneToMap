"""L2 math tests for scale-invariant log-depth, edge-aware normal smoothness & anisotropy (M5.P2.1)."""
from __future__ import annotations

import torch

from d2m.blindspots.regularizers import (
    anisotropy_scale_loss,
    depth_to_normals_fisheye,
    edge_aware_normal_smoothness_loss,
    masked_depth_loss,
)


def test_masked_depth_loss_identity_scale_invariance_and_grad() -> None:
    gt = torch.linspace(2.0, 10.0, 64 * 64).reshape(64, 64)
    mask = torch.ones((64, 64), dtype=torch.bool)

    loss_id = masked_depth_loss(gt, gt, mask)
    assert float(loss_id.item()) < 1e-6

    # Constant multiplicative scale shift must leave median-centered log-depth loss at ~0.
    loss_scaled = masked_depth_loss(gt * 2.5, gt, mask)
    assert float(loss_scaled.item()) < 1e-5

    pred = (gt * 1.2 + torch.linspace(-0.5, 0.5, 64 * 64).reshape(64, 64)).clone().detach().requires_grad_(True)
    loss_pert = masked_depth_loss(pred, gt, mask)
    assert float(loss_pert.item()) > 1e-3
    loss_pert.backward()
    assert pred.grad is not None and bool(torch.isfinite(pred.grad).all().item())
    assert float(pred.grad.abs().sum().item()) > 0.0


def test_edge_aware_normal_smoothness_flattens_noisy_plane_without_offset_drift() -> None:
    torch.manual_seed(11)
    h, w = 64, 64
    K = torch.tensor([[60.0, 0.0, 31.5], [0.0, 60.0, 31.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
    mask = torch.ones((h, w), dtype=torch.bool)
    uniform_rgb = torch.full((h, w, 3), 0.5, dtype=torch.float32)

    noise = torch.randn((h, w), dtype=torch.float32) * 0.08
    noise = noise - noise.mean()
    # Start with a noisy planar wall around r = 4.0 m.
    init_depth = (4.0 + noise).clone()
    depth_param = init_depth.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([depth_param], lr=0.02)

    inner = (slice(4, -4), slice(4, -4))
    std_before = float(init_depth[inner].std().item())
    loss_before = float(
        edge_aware_normal_smoothness_loss(
            depth_to_normals_fisheye(init_depth, K), uniform_rgb, mask
        ).item()
    )

    for _ in range(40):
        opt.zero_grad()
        normals = depth_to_normals_fisheye(depth_param, K)
        loss = edge_aware_normal_smoothness_loss(normals, uniform_rgb, mask)
        loss.backward()
        opt.step()

    with torch.no_grad():
        std_after = float(depth_param[inner].std().item())
        mean_after = float(depth_param[inner].mean().item())
        loss_after = float(
            edge_aware_normal_smoothness_loss(
                depth_to_normals_fisheye(depth_param, K), uniform_rgb, mask
            ).item()
        )

    assert loss_after < loss_before
    assert std_after < 0.6 * std_before
    assert abs(mean_after - 4.0) < 0.05

    # Strong RGB step edge across the middle must reduce the smoothness penalty.
    rgb_edge = torch.zeros((h, w, 3), dtype=torch.float32)
    rgb_edge[:, w // 2 :, :] = 1.0
    step_depth = torch.full((h, w), 3.0, dtype=torch.float32)
    step_depth[:, w // 2 :] = 6.0
    step_normals = depth_to_normals_fisheye(step_depth, K)
    l_no_edge = float(edge_aware_normal_smoothness_loss(step_normals, uniform_rgb, mask).item())
    l_with_edge = float(edge_aware_normal_smoothness_loss(step_normals, rgb_edge, mask).item())
    assert l_with_edge < l_no_edge


def test_anisotropy_scale_loss_penalizes_needles_only() -> None:
    iso = torch.tensor([[0.1, 0.1, 0.1], [0.5, 0.1, 0.2]], dtype=torch.float32, requires_grad=True)
    assert float(anisotropy_scale_loss(iso, max_ratio=10.0).item()) == 0.0

    needle = torch.tensor([[1.0, 0.01, 0.01]], dtype=torch.float32, requires_grad=True)
    loss = anisotropy_scale_loss(needle, max_ratio=10.0)
    assert float(loss.item()) > 80.0
    loss.backward()
    assert needle.grad is not None and bool(torch.isfinite(needle.grad).all().item())
