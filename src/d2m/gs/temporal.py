"""Temporal t-1 -> t incremental disocclusion / high-error Gaussian seeder (M4.P2.2)."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from d2m.gs.init_points import GaussianModel, unproject_frame_to_world
from d2m.gs.rasterizer import render_fisheye


def seed_gaussians_from_frame(
    model: GaussianModel,
    rgb: torch.Tensor | np.ndarray,         # [H, W, 3] float [0, 1] or uint8
    depth_m: torch.Tensor | np.ndarray,     # [H, W] float32 metric depth
    viewmat: torch.Tensor,                  # [1, 4, 4]
    K: torch.Tensor,                        # [1, 3, 3]
    radial: torch.Tensor | None,
    mask: torch.Tensor,                     # [H, W] bool active fisheye circle
    *,
    alpha_thresh: float = 0.5,
    err_thresh: float = 0.12,
    stride: int = 6,
    max_new_per_frame: int = 8000,
    max_gaussians: int = 300_000,
    active_sh_degree: int = 0,
    init_opacity: float = 0.5,
    min_depth_m: float = 0.3,
    max_depth_m: float = 60.0,
    append: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Render current *model* at keyframe ``t`` and spawn Gaussians in disoccluded/high-error zones.

    Computes ``seed_mask = mask & ((alpha < alpha_thresh) | (L1_rgb > err_thresh))``,
    unprojects M2 metric depth on a ``stride x stride`` grid, respects *max_new_per_frame*
    and *max_gaussians*, and appends new Gaussians directly to *model*.
    """
    dev = model.device
    rgb_t = rgb.to(device=dev, dtype=torch.float32) if isinstance(rgb, torch.Tensor) else torch.from_numpy(np.asarray(rgb)).to(device=dev, dtype=torch.float32)
    if rgb_t.max().item() > 1.5:
        rgb_t = rgb_t / 255.0
    rgb_t = rgb_t.clamp(0.0, 1.0)

    mask_t = mask.to(device=dev, dtype=torch.bool)
    h, w = mask_t.shape[:2]
    vm = viewmat.to(device=dev, dtype=torch.float32)
    if vm.ndim == 2:
        vm = vm.unsqueeze(0)
    K_t = K.to(device=dev, dtype=torch.float32)
    if K_t.ndim == 2:
        K_t = K_t.unsqueeze(0)
    rad_t = radial.to(device=dev, dtype=torch.float32) if radial is not None else None
    if rad_t is not None and rad_t.ndim == 1:
        rad_t = rad_t.unsqueeze(0)

    with torch.no_grad():
        pred_rgb, pred_alpha, _pred_depth, _meta = render_fisheye(
            means=model.means,
            quats=model.activated_quats(),
            scales=model.activated_scales(),
            opacities=model.activated_opacities(),
            colors=model.colors_sh(active_sh_degree=active_sh_degree),
            viewmat=vm,
            K=K_t,
            width=w,
            height=h,
            sh_degree=active_sh_degree,
            radial_coeffs=rad_t,
            with_ut=False,
            render_mode="RGB+ED",
        )
        l1_map = torch.abs(pred_rgb.clamp(0.0, 1.0) - rgb_t).mean(dim=-1)
        seed_mask = mask_t & ((pred_alpha < alpha_thresh) | (l1_map > err_thresh))

        mean_alpha = float(pred_alpha[mask_t].mean().item()) if bool(mask_t.any()) else 0.0
        mean_l1 = float(l1_map[mask_t].mean().item()) if bool(mask_t.any()) else 0.0
        seed_px = int(seed_mask.sum().item())

    remaining = max(0, int(max_gaussians) - model.num_gaussians)
    cap = min(int(max_new_per_frame), remaining)
    added = 0

    if append and cap > 0 and seed_px > 0:
        new_xyz, new_rgb, new_scales = unproject_frame_to_world(
            rgb_t, depth_m, vm, K_t, rad_t, seed_mask,
            stride=stride, min_depth_m=min_depth_m, max_depth_m=max_depth_m, device=dev,
        )
        if len(new_xyz) > cap:
            gen = torch.Generator(device=dev).manual_seed(seed)
            idx = torch.randperm(len(new_xyz), generator=gen, device=dev)[:cap]
            new_xyz, new_rgb, new_scales = new_xyz[idx], new_rgb[idx], new_scales[idx]
        if len(new_xyz) > 0:
            added = model.append_gaussians(new_xyz, new_rgb, new_scales, init_opacity=init_opacity)

    return {
        "seed_pixels": seed_px,
        "added_gaussians": added,
        "total_gaussians": model.num_gaussians,
        "mean_alpha_in_mask": round(mean_alpha, 4),
        "mean_l1_in_mask": round(mean_l1, 4),
    }
