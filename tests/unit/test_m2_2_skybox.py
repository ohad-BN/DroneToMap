"""Unit & math tests for DirectionalSkybox (M2.2.P1)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from d2m.gs.skybox import DirectionalSkybox


def test_camera_ray_unit_norms_pinhole_and_fisheye() -> None:
    sky = DirectionalSkybox(res=16)
    K_pin = torch.tensor([[[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]]])
    rays_pin = sky.compute_camera_rays_cam(K_pin, 64, 64, camera_model="pinhole")
    assert rays_pin.shape == (64, 64, 3)
    norms_pin = torch.linalg.norm(rays_pin, dim=-1)
    assert float((norms_pin - 1.0).abs().max().item()) < 1e-5

    K_fish = torch.tensor([[[20.0, 0.0, 32.0], [0.0, 20.0, 32.0], [0.0, 0.0, 1.0]]])
    radial = torch.tensor([[0.05, -0.01, 0.002, 0.0]])
    rays_fish = sky.compute_camera_rays_cam(
        K_fish, 64, 64, camera_model="fisheye", radial_coeffs=radial
    )
    assert rays_fish.shape == (64, 64, 3)
    norms_fish = torch.linalg.norm(rays_fish, dim=-1)
    assert float((norms_fish - 1.0).abs().max().item()) < 1e-5


def test_cubemap_gradient_fit_and_seam_loss() -> None:
    torch.manual_seed(0)
    sky = DirectionalSkybox(res=16, init_rgb=(0.5, 0.5, 0.5))
    opt = torch.optim.Adam(sky.parameters(), lr=0.2)

    viewmat = torch.eye(4).unsqueeze(0)
    K = torch.tensor([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]])
    rays_cam = sky.compute_camera_rays_cam(K, 32, 32, camera_model="pinhole")
    target = (rays_cam * 0.5 + 0.5).clamp(0.05, 0.95)
    alpha = torch.full((32, 32), 0.25)
    pred_fg = torch.zeros((32, 32, 3))

    loss_init = float("inf")
    loss_final = float("inf")
    for step in range(80):
        opt.zero_grad()
        sky_rgb = sky.sample_view(viewmat, K, 32, 32, camera_model="pinhole")
        comp = pred_fg + (1.0 - alpha).unsqueeze(-1) * sky_rgb
        target_comp = pred_fg + (1.0 - alpha).unsqueeze(-1) * target
        loss = F.mse_loss(comp, target_comp) + 0.01 * sky.tv_loss()
        loss.backward()
        opt.step()
        if step == 0:
            loss_init = float(loss.item())
        loss_final = float(loss.item())

    assert sky.logits.grad is not None
    assert loss_final < loss_init * 0.05
    assert float(sky.tv_loss().item()) < 0.05


def test_cubemap_seam_continuity_across_uniform_and_save_roundtrip(tmp_path: Path) -> None:
    sky = DirectionalSkybox(res=16, init_rgb=(0.3, 0.6, 0.9))
    assert float(sky.tv_loss().item()) < 1e-8

    # Check edge directions across +X/+Y/+Z
    v1 = F.normalize(torch.tensor([[1.0 + 1e-3, 1.0, 0.2]]), dim=-1)
    v2 = F.normalize(torch.tensor([[1.0 - 1e-3, 1.0, 0.2]]), dim=-1)
    assert float((sky.sample_dirs(v1) - sky.sample_dirs(v2)).abs().max().item()) < 1e-5

    npz_path = sky.save_npz(tmp_path / "skybox.npz")
    loaded = DirectionalSkybox.from_npz(npz_path, device="cpu")
    assert loaded.res == sky.res
    assert float((loaded.faces_rgb - sky.faces_rgb).abs().max().item()) < 1e-4

    eq_path = tmp_path / "skybox_equirect.png"
    img = loaded.export_equirect_image(eq_path, height=64, width=128)
    assert img.shape == (64, 128, 3)
    assert img.dtype == np.uint8
    assert eq_path.is_file()
    assert math.isfinite(float(img.mean()))
