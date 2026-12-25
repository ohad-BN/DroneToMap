"""Geometric depth, edge-aware surface-normal & anisotropy regularizers (M5.P2.1)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from d2m.pose.rig import unproject_kb

_RAY_GRID_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _get_fisheye_ray_grid(
    height: int,
    width: int,
    K: torch.Tensor,
    radial_coeffs: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor:
    K_t = K[0] if K.ndim == 3 else K
    f = float(K_t[0, 0].item())
    cx = float(K_t[0, 2].item())
    cy = float(K_t[1, 2].item())
    if radial_coeffs is not None:
        rad = radial_coeffs.reshape(-1)
        k1 = float(rad[0].item()) if len(rad) >= 1 else 0.0
        k2 = float(rad[1].item()) if len(rad) >= 2 else 0.0
    else:
        k1 = k2 = 0.0

    key = (int(height), int(width), round(f, 3), round(cx, 3), round(cy, 3), round(k1, 5), round(k2, 5), str(device))
    cached = _RAY_GRID_CACHE.get(key)
    if cached is not None:
        return cached

    with torch.no_grad():
        ys = torch.arange(height, device=device, dtype=torch.float64)
        xs = torch.arange(width, device=device, dtype=torch.float64)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        uv = torch.stack([xx, yy], dim=-1).reshape(-1, 2)
        rays = unproject_kb(uv, f, cx, cy, k1, k2).reshape(height, width, 3).float()
        rays = rays / torch.clamp(torch.linalg.norm(rays, dim=-1, keepdim=True), min=1e-8)

    _RAY_GRID_CACHE[key] = rays
    return rays


def masked_depth_loss(
    pred_depth: torch.Tensor,
    gt_depth_m: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: torch.Tensor | None = None,
    min_alpha: float = 0.5,
    min_depth_m: float = 0.4,
    max_depth_m: float = 60.0,
) -> torch.Tensor:
    """Scale-invariant median-centered log-depth Smooth-L1 loss inside active fisheye circle."""
    valid = (
        mask.to(dtype=torch.bool)
        & torch.isfinite(pred_depth)
        & torch.isfinite(gt_depth_m)
        & (pred_depth >= float(min_depth_m))
        & (pred_depth <= float(max_depth_m))
        & (gt_depth_m >= float(min_depth_m))
        & (gt_depth_m <= float(max_depth_m))
    )
    if alpha is not None:
        valid = valid & (alpha >= float(min_alpha))

    if int(valid.sum().item()) < 16:
        return pred_depth.sum() * 0.0

    p_log = torch.log(pred_depth[valid].clamp(min=float(min_depth_m)))
    g_log = torch.log(gt_depth_m[valid].clamp(min=float(min_depth_m)))
    diff = p_log - g_log
    shift = diff.detach().median()
    centered = diff - shift
    return F.smooth_l1_loss(centered, torch.zeros_like(centered), beta=0.1)


def depth_to_normals_fisheye(
    depth_map: torch.Tensor,
    K: torch.Tensor,
    radial_coeffs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``[H, W, 3]`` unit surface normals from a fisheye radial-depth map."""
    h, w = int(depth_map.shape[0]), int(depth_map.shape[1])
    rays = _get_fisheye_ray_grid(h, w, K, radial_coeffs, depth_map.device).to(dtype=depth_map.dtype)
    pts = rays * depth_map.clamp(min=1e-3).unsqueeze(-1)

    dx = pts[1:-1, 2:, :] - pts[1:-1, :-2, :]
    dy = pts[2:, 1:-1, :] - pts[:-2, 1:-1, :]
    cross = torch.cross(dx, dy, dim=-1)
    normals_inner = cross / torch.clamp(torch.linalg.norm(cross, dim=-1, keepdim=True), min=1e-8)

    normals = torch.zeros((h, w, 3), dtype=depth_map.dtype, device=depth_map.device)
    normals[..., 2] = 1.0
    normals[1:-1, 1:-1, :] = normals_inner
    return normals


def edge_aware_normal_smoothness_loss(
    pred_normals: torch.Tensor,
    gt_rgb: torch.Tensor,
    mask: torch.Tensor,
    *,
    edge_sigma: float = 0.08,
) -> torch.Tensor:
    """Edge-aware smoothness penalty ``sum w_ij * (1 - cos(n_i, n_j))`` on interior pixels."""
    if pred_normals.shape[0] < 6 or pred_normals.shape[1] < 6:
        return pred_normals.sum() * 0.0

    # Strip 2-px border so 1-px normal padding never affects smoothness loss.
    n = pred_normals[2:-2, 2:-2, :]
    img = gt_rgb[2:-2, 2:-2, :].detach()
    m = mask[2:-2, 2:-2].to(dtype=torch.bool)
    sigma = max(float(edge_sigma), 1e-4)

    # Horizontal neighbors
    mh = (m[:, :-1] & m[:, 1:]).to(dtype=n.dtype)
    dh_rgb = torch.abs(img[:, :-1, :] - img[:, 1:, :]).mean(dim=-1)
    wh = torch.exp(-dh_rgb / sigma) * mh
    cos_h = (n[:, :-1, :] * n[:, 1:, :]).sum(dim=-1).clamp(-1.0, 1.0)
    loss_h = (wh * (1.0 - cos_h)).sum() / torch.clamp(mh.sum(), min=1.0)

    # Vertical neighbors
    mv = (m[:-1, :] & m[1:, :]).to(dtype=n.dtype)
    dv_rgb = torch.abs(img[:-1, :, :] - img[1:, :, :]).mean(dim=-1)
    wv = torch.exp(-dv_rgb / sigma) * mv
    cos_v = (n[:-1, :, :] * n[1:, :, :]).sum(dim=-1).clamp(-1.0, 1.0)
    loss_v = (wv * (1.0 - cos_v)).sum() / torch.clamp(mv.sum(), min=1.0)

    return 0.5 * (loss_h + loss_v)


def anisotropy_scale_loss(
    scales_lin: torch.Tensor,
    *,
    max_ratio: float = 10.0,
) -> torch.Tensor:
    """Penalize needle/spike Gaussians whose ``s_max / s_min`` exceeds *max_ratio*."""
    s_max = scales_lin.max(dim=-1).values
    s_min = scales_lin.min(dim=-1).values.clamp(min=1e-6)
    return F.relu((s_max / s_min) - float(max_ratio)).mean()
