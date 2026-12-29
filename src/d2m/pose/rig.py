"""Differentiable PyTorch so(3) Lie algebra, Kannala-Brandt fisheye model & DualFisheyeRig (M3.P1.3).

Confirmed DJI Avata 360 mounting geometry (M2 visual check):
* Stream 0 (``lens_id=0``, ``top_zenith``) looks UP along ``+Z_body`` (sky / building tops / treetops).
* Stream 1 (``lens_id=1``, ``bottom_nadir``) looks DOWN along ``-Z_body`` (parking lot / pavement / rich static texture).
* Camera frame convention: ``+x`` right, ``+y`` down, ``+z`` optical axis forward.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _skew(v: torch.Tensor) -> torch.Tensor:
    """Skew-symmetric cross-product matrix ``[v]_x`` for ``[..., 3]``."""
    zero = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    return torch.stack(
        [
            torch.stack([zero, -vz, vy], dim=-1),
            torch.stack([vz, zero, -vx], dim=-1),
            torch.stack([-vy, vx, zero], dim=-1),
        ],
        dim=-2,
    )


def so3_exp(omega: torch.Tensor) -> torch.Tensor:
    """Rodrigues exponential map ``so(3) -> SO(3)`` with Taylor stability near ``theta = 0``."""
    theta_sq = (omega * omega).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(torch.clamp(theta_sq, min=1e-24))

    small = theta < 1e-4
    # Safe denominators
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    theta_sq_safe = torch.where(small, torch.ones_like(theta_sq), theta_sq)

    A = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta_safe) / theta_safe,
    )
    B = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta_safe)) / theta_sq_safe,
    )

    K = _skew(omega)
    eye = torch.eye(3, dtype=omega.dtype, device=omega.device).expand(*omega.shape[:-1], 3, 3)
    return eye + A[..., None] * K + B[..., None] * (K @ K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Logarithm map ``SO(3) -> so(3)`` returning axis-angle vector ``omega [..., 3]``."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_t = torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_t)

    # Skew part (R - R^T) / 2
    v = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    ) * 0.5

    small = theta < 1e-4
    theta_safe = torch.where(small, torch.ones_like(theta), theta)
    scale = torch.where(
        small,
        1.0 + (theta * theta) / 6.0,
        theta_safe / torch.sin(theta_safe),
    )
    return v * scale[..., None]


def quat_wxyz_to_rotmat(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert ``(w, x, y, z)`` quaternion tensor ``[..., 4]`` to rotation matrix ``[..., 3, 3]``."""
    q = q_wxyz / torch.clamp(torch.linalg.norm(q_wxyz, dim=-1, keepdim=True), min=1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1),
            torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1),
            torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1),
        ],
        dim=-2,
    )


def project_kb(
    pts_cam: torch.Tensor,
    f: torch.Tensor | float,
    cx: torch.Tensor | float,
    cy: torch.Tensor | float,
    k1: torch.Tensor | float = 0.0,
    k2: torch.Tensor | float = 0.0,
    k3: torch.Tensor | float = 0.0,
    k4: torch.Tensor | float = 0.0,
    *,
    max_theta_rad: float = math.radians(105.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable 4-term Kannala-Brandt fisheye projection (OPENCV_FISHEYE).

    ``theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)``.
    Returns ``(uv [..., 2], radial_dist [...], valid_mask [...])``.
    """
    x, y, z = pts_cam[..., 0], pts_cam[..., 1], pts_cam[..., 2]
    r_xy = torch.sqrt(torch.clamp(x * x + y * y, min=1e-24))
    radial = torch.sqrt(torch.clamp(x * x + y * y + z * z, min=1e-24))
    theta = torch.atan2(r_xy, z)
    t2 = theta * theta
    t4 = t2 * t2
    t6 = t4 * t2
    t8 = t4 * t4
    theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8)

    on_axis = r_xy < 1e-12
    safe_rxy = torch.where(on_axis, torch.ones_like(r_xy), r_xy)
    ux = torch.where(on_axis, torch.zeros_like(x), x / safe_rxy)
    uy = torch.where(on_axis, torch.zeros_like(y), y / safe_rxy)

    rad_px = f * theta_d
    u = cx + rad_px * ux
    v = cy + rad_px * uy
    uv = torch.stack([u, v], dim=-1)
    valid = torch.isfinite(radial) & (radial > 1e-4) & (theta <= max_theta_rad)
    return uv, radial, valid


def unproject_kb(
    uv: torch.Tensor,
    f: torch.Tensor | float,
    cx: torch.Tensor | float,
    cy: torch.Tensor | float,
    k1: torch.Tensor | float = 0.0,
    k2: torch.Tensor | float = 0.0,
    k3: torch.Tensor | float = 0.0,
    k4: torch.Tensor | float = 0.0,
    *,
    n_iters: int = 8,
) -> torch.Tensor:
    """Invert 4-term Kannala-Brandt projection via Newton-Raphson to unit bearing vectors ``[..., 3]``."""
    dx = (uv[..., 0] - cx) / f
    dy = (uv[..., 1] - cy) / f
    theta_d = torch.sqrt(torch.clamp(dx * dx + dy * dy, min=1e-24))

    on_axis = theta_d < 1e-12
    theta = theta_d.clone()
    for _ in range(n_iters):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        poly = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d
        dpoly = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        theta = theta - poly / torch.where(dpoly.abs() > 1e-6, dpoly, torch.ones_like(dpoly))

    safe_td = torch.where(on_axis, torch.ones_like(theta_d), theta_d)
    dir_x = torch.where(on_axis, torch.zeros_like(dx), dx / safe_td)
    dir_y = torch.where(on_axis, torch.zeros_like(dy), dy / safe_td)

    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    rays = torch.stack([sin_t * dir_x, sin_t * dir_y, cos_t], dim=-1)
    return rays / torch.clamp(torch.linalg.norm(rays, dim=-1, keepdim=True), min=1e-12)


def scale_principal_point(c: float, scale: float) -> float:
    """Rescale a principal point stored with integer pixel centres (pixel ``i`` centred at ``i``).

    Image resizing maps pixel *edges* linearly, so ``c * scale`` alone is off by ``(scale - 1) / 2`` px.
    """
    return (float(c) + 0.5) * float(scale) - 0.5


def active_circle_mask(width: int, height: int, valid_frac: float = 0.94) -> np.ndarray:
    """Boolean mask ``[H, W]`` excluding outer black fisheye bezel (``r <= valid_frac * r_max``)."""
    if not (0.0 < valid_frac <= 1.0):
        raise ValueError(f"valid_frac must be in (0, 1], got {valid_frac}")
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    r_max = min(width, height) * 0.5 * valid_frac
    us = np.arange(width, dtype=np.float32)
    vs = np.arange(height, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    return np.hypot(uu - cx, vv - cy) <= r_max


def default_top_zenith_R_cam_from_body() -> np.ndarray:
    """Initial mounting rotation mapping body ENU-aligned axes to TOP (zenith) camera frame.

    Body frame: ``+x`` right/east, ``+y`` forward/north, ``+z`` up.
    Top camera: ``+z_cam = +Z_body`` (UP), ``+x_cam = +X_body``, ``+y_cam = +Y_body`` (identity, det=+1).
    """
    return np.eye(3, dtype=np.float64)


def default_bottom_nadir_R_cam_from_body() -> np.ndarray:
    """Initial mounting rotation mapping body axes to BOTTOM (nadir) camera frame.

    180 deg rotation about X: ``+z_cam = -Z_body`` (DOWN), ``+x_cam = +X_body``, ``+y_cam = -Y_body`` (det=+1).
    """
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )


class DualFisheyeRig:
    """Helper composing world-to-camera matrices for the top/bottom rigid dual-fisheye rig."""

    def __init__(
        self,
        R_cb_top: torch.Tensor,
        R_cb_bot: torch.Tensor,
        t_cb_top: torch.Tensor | None = None,
        t_cb_bot: torch.Tensor | None = None,
    ) -> None:
        self.R_cb_top = R_cb_top
        self.R_cb_bot = R_cb_bot
        zero = torch.zeros(3, dtype=R_cb_top.dtype, device=R_cb_top.device)
        self.t_cb_top = zero if t_cb_top is None else t_cb_top
        self.t_cb_bot = zero if t_cb_bot is None else t_cb_bot

    def world_to_cam(
        self,
        R_wb: torch.Tensor,
        t_wb: torch.Tensor,
        lens_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(R_cw, t_cw)`` mapping world point ``X_w`` to camera point ``X_c = R_cw X_w + t_cw``.

        Given body pose ``X_w = R_wb X_b + t_wb`` and lens mount ``X_c = R_cb X_b + t_cb``.
        """
        R_cb = self.R_cb_top if lens_id == 0 else self.R_cb_bot
        t_cb = self.t_cb_top if lens_id == 0 else self.t_cb_bot
        R_bw = R_wb.transpose(-1, -2)
        R_cw = R_cb @ R_bw
        t_cw = -(R_cw @ t_wb.unsqueeze(-1)).squeeze(-1) + t_cb
        return R_cw, t_cw

    def world_to_cam_4x4(self, R_wb: torch.Tensor, t_wb: torch.Tensor, lens_id: int) -> torch.Tensor:
        R_cw, t_cw = self.world_to_cam(R_wb, t_wb, lens_id)
        T = torch.eye(4, dtype=R_cw.dtype, device=R_cw.device).expand(*R_cw.shape[:-2], 4, 4).clone()
        T[..., :3, :3] = R_cw
        T[..., :3, 3] = t_cw
        return T
