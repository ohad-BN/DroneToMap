"""Equidistant dual-fisheye & unit-sphere ray geometry (M2.P2.1).

Camera coordinate convention (right-handed):
* ``+x``: right
* ``+y``: down (image row direction)
* ``+z``: forward (optical axis)
"""
from __future__ import annotations

import math

import numpy as np


def _fisheye_params(width: int, height: int, fov_deg: float) -> tuple[float, float, float, float, float]:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: {width}x{height}")
    if not (0.0 < fov_deg <= 260.0):
        raise ValueError(f"fov_deg must be in (0, 260], got {fov_deg}")
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    r_max = min(width, height) * 0.5
    theta_max = math.radians(fov_deg * 0.5)
    f = r_max / theta_max  # equidistant model: r = f * theta
    return cx, cy, r_max, theta_max, f


def build_fisheye_rays(
    width: int,
    height: int,
    fov_deg: float = 190.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unit viewing rays ``[H, W, 3]`` and valid-circle mask ``[H, W]``."""
    cx, cy, r_max, _theta_max, f = _fisheye_params(width, height, fov_deg)
    us = np.arange(width, dtype=np.float32)
    vs = np.arange(height, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    dx = uu - cx
    dy = vv - cy
    r = np.hypot(dx, dy)

    valid = r <= (r_max + 1e-4)
    theta = r / f
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    safe_r = np.where(r > 1e-7, r, 1.0)
    cos_p = np.where(r > 1e-7, dx / safe_r, 0.0)
    sin_p = np.where(r > 1e-7, dy / safe_r, 0.0)

    rx = sin_t * cos_p
    ry = sin_t * sin_p
    rz = cos_t
    rays = np.stack([rx, ry, rz], axis=-1).astype(np.float32)
    # Re-normalize defensively
    norms = np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = rays / np.maximum(norms, 1e-8)
    return rays, valid


def unproject_fisheye(
    depth: np.ndarray,
    fov_deg: float = 190.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject radial depth ``[H, W]`` to 3D camera points ``X = d * v``."""
    h, w = depth.shape[:2]
    rays, circle_valid = build_fisheye_rays(w, h, fov_deg=fov_deg)
    d = np.asarray(depth, dtype=np.float32)
    valid = circle_valid & np.isfinite(d) & (d > 1e-4)
    points = rays * np.where(valid, d, 0.0)[..., None]
    return points, valid


def project_fisheye(
    points_cam: np.ndarray,
    width: int,
    height: int,
    fov_deg: float = 190.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D camera points ``[N, 3]`` into equidistant fisheye pixel coordinates.

    Returns ``(uv [N, 2], radial_dist [N], valid_mask [N])``.
    """
    pts = np.asarray(points_cam, dtype=np.float32)
    cx, cy, r_max, theta_max, f = _fisheye_params(width, height, fov_deg)

    radial = np.linalg.norm(pts, axis=-1)
    safe_rad = np.where(radial > 1e-7, radial, 1.0)
    cos_t = np.clip(pts[..., 2] / safe_rad, -1.0, 1.0)
    theta = np.arccos(cos_t)

    rho_xy = np.hypot(pts[..., 0], pts[..., 1])
    safe_rho = np.where(rho_xy > 1e-7, rho_xy, 1.0)
    dir_x = np.where(rho_xy > 1e-7, pts[..., 0] / safe_rho, 0.0)
    dir_y = np.where(rho_xy > 1e-7, pts[..., 1] / safe_rho, 0.0)

    r = f * theta
    u = cx + r * dir_x
    v = cy + r * dir_y

    valid = (
        np.isfinite(radial)
        & (radial > 1e-4)
        & (theta <= theta_max + 1e-4)
        & (r <= r_max + 1e-3)
        & (u >= -0.5)
        & (u <= width - 0.5)
        & (v >= -0.5)
        & (v <= height - 0.5)
    )
    uv = np.stack([u, v], axis=-1).astype(np.float32)
    return uv, radial.astype(np.float32), valid


def dirs_to_equirect_uv(dirs: np.ndarray, width: int, height: int) -> np.ndarray:
    """Map unit 3D direction vectors ``[..., 3]`` to equirectangular pixel ``(u, v)``."""
    d = np.asarray(dirs, dtype=np.float32)
    norm = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-8)
    dn = d / norm
    lon = np.arctan2(dn[..., 0], dn[..., 2])  # [-pi, pi]
    lat = np.arcsin(np.clip(-dn[..., 1], -1.0, 1.0))  # [-pi/2, pi/2], +y down
    u = (lon / (2.0 * math.pi) + 0.5) * width
    v = (0.5 - lat / math.pi) * height
    return np.stack([u, v], axis=-1).astype(np.float32)


def equirect_uv_to_dirs(width: int, height: int) -> np.ndarray:
    """Generate unit direction vectors ``[H, W, 3]`` for an equirectangular image."""
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height
    uu, vv = np.meshgrid(u, v)
    lon = (uu - 0.5) * (2.0 * math.pi)
    lat = (0.5 - vv) * math.pi
    cos_lat = np.cos(lat)
    rx = cos_lat * np.sin(lon)
    ry = -np.sin(lat)
    rz = cos_lat * np.cos(lon)
    return np.stack([rx, ry, rz], axis=-1).astype(np.float32)
