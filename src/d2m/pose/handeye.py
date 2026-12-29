"""Automatic hand-eye mounting rotation (R_cam_from_body) & multi-view triangulation (M3.P3)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from d2m.depth.warp import warp_frame
from d2m.pose.rig import so3_log


def _kabsch_so3(vecs_body: np.ndarray, vecs_cam: np.ndarray) -> np.ndarray:
    """Find proper ``R_cb in SO(3)`` minimizing ``sum ||R_cb @ b_k - c_k||^2``."""
    H = vecs_cam.T @ vecs_body  # [3, 3]
    U, _s, Vt = np.linalg.svd(H)
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R.astype(np.float64)


def _rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    omega = so3_log(torch.from_numpy(np.asarray(R, dtype=np.float64))).numpy()
    return omega


def solve_handeye_rotation(
    R_body_rel_list: list[np.ndarray],
    R_cam_rel_list: list[np.ndarray],
    *,
    min_angle_deg: float = 1.0,
    inlier_thresh_deg: float = 5.0,
    ransac_iters: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Solve fixed mounting rotation ``R_cb`` satisfying ``R_cam_rel = R_cb @ R_body_rel @ R_cb.T``.

    Uses axis-angle mapping ``omega_cam = R_cb @ omega_body`` with Kabsch/SVD + RANSAC.
    """
    b_axes: list[np.ndarray] = []
    c_axes: list[np.ndarray] = []
    b_angles: list[float] = []

    for Rb, Rc in zip(R_body_rel_list, R_cam_rel_list):
        wb = _rotmat_to_axis_angle(Rb)
        wc = _rotmat_to_axis_angle(Rc)
        nb = float(np.linalg.norm(wb))
        nc = float(np.linalg.norm(wc))
        if math.degrees(nb) < min_angle_deg or math.degrees(nc) < min_angle_deg:
            continue
        b_axes.append(wb / nb)
        c_axes.append(wc / nc)
        b_angles.append(math.degrees(nb))

    if len(b_axes) < 2:
        raise ValueError(
            f"Need at least 2 rotation pairs with excitation >= {min_angle_deg} deg, got {len(b_axes)}."
        )

    B = np.vstack(b_axes)  # [N, 3]
    C = np.vstack(c_axes)  # [N, 3]

    def _angle_errors(R: np.ndarray) -> np.ndarray:
        pred = (R @ B.T).T
        dots = np.clip(np.sum(pred * C, axis=1), -1.0, 1.0)
        return np.degrees(np.arccos(dots))

    if len(B) == 2:
        R_best = _kabsch_so3(B, C)
        inliers = _angle_errors(R_best) <= inlier_thresh_deg
    else:
        rng = np.random.default_rng(seed)
        best_inliers = np.zeros(len(B), dtype=bool)
        best_score = -1.0
        R_best = np.eye(3, dtype=np.float64)
        for _ in range(ransac_iters):
            idx = rng.choice(len(B), size=min(3, len(B)), replace=False)
            R_cand = _kabsch_so3(B[idx], C[idx])
            errs = _angle_errors(R_cand)
            inl = errs <= inlier_thresh_deg
            score = float(np.sum(inl)) - 1e-3 * float(np.mean(errs[inl]) if np.any(inl) else 180.0)
            if score > best_score:
                best_score = score
                best_inliers = inl
                R_best = R_cand
        if int(np.sum(best_inliers)) >= 2:
            R_best = _kabsch_so3(B[best_inliers], C[best_inliers])
            inliers = _angle_errors(R_best) <= inlier_thresh_deg
        else:
            R_best = _kabsch_so3(B, C)
            inliers = _angle_errors(R_best) <= inlier_thresh_deg

    final_errs = _angle_errors(R_best)
    return {
        "R_cam_from_body": R_best,
        "used_pairs": len(B),
        "inlier_count": int(np.sum(inliers)),
        "median_axis_err_deg": round(float(np.median(final_errs[inliers] if np.any(inliers) else final_errs)), 3),
        "mean_excitation_deg": round(float(np.mean(b_angles)), 3),
    }


def _intrinsics_table(intrinsics_by_lens: dict[int, dict[str, float]], lens: np.ndarray) -> np.ndarray:
    """``[N, 7]`` rows ``(f, cx, cy, k1, k2, k3, k4)`` for each entry of *lens*."""
    table = np.zeros((max(intrinsics_by_lens) + 1, 7), dtype=np.float64)
    for lid, intr in intrinsics_by_lens.items():
        table[lid] = [float(intr.get(k, 0.0)) for k in ("f", "cx", "cy", "k1", "k2", "k3", "k4")]
    return table[lens]


def _unproject_kb_np(uv: np.ndarray, intr: np.ndarray, n_iters: int = 8) -> np.ndarray:
    """Unit rays ``[N, 3]`` of pixels *uv* ``[N, 2]`` with per-row intrinsics ``[N, 7]``."""
    f, cx, cy, k1, k2, k3, k4 = intr.T
    dx, dy = (uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f
    theta_d = np.hypot(dx, dy)
    theta = theta_d.copy()
    for _ in range(n_iters):
        t2 = theta * theta
        poly = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
        slope = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
        theta -= poly / np.where(np.abs(slope) > 1e-6, slope, 1.0)
    centre = theta_d < 1e-12
    scale = np.where(centre, 0.0, np.sin(theta) / np.where(centre, 1.0, theta_d))
    rays = np.stack([scale * dx, scale * dy, np.where(centre, 1.0, np.cos(theta))], axis=1)
    return rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)


def _project_kb_np(
    p_c: np.ndarray, intr: np.ndarray, max_theta_rad: float = math.radians(105.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Pixels ``[N, 2]`` of camera-space points and whether each lies in the lens's field of view."""
    f, cx, cy, k1, k2, k3, k4 = intr.T
    r_xy = np.hypot(p_c[:, 0], p_c[:, 1])
    radial = np.linalg.norm(p_c, axis=1)
    theta = np.arctan2(r_xy, p_c[:, 2])
    ok = np.isfinite(radial) & (radial > 1e-4) & (theta <= max_theta_rad)
    t2 = theta * theta
    theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
    scale = np.where(r_xy < 1e-12, 0.0, f * theta_d / np.where(r_xy < 1e-12, 1.0, r_xy))
    return np.stack([cx + scale * p_c[:, 0], cy + scale * p_c[:, 1]], axis=1), ok


def triangulate_tracks_midpoint(
    tracks: list[list[tuple[int, int, float, float]]],
    w2c_by_lens: dict[int, np.ndarray],
    intrinsics_by_lens: dict[int, dict[str, float]],
    *,
    min_depth_m: float = 0.2,
    max_depth_m: float = 120.0,
    max_reproj_px: float = 10.0,
    min_parallax_deg: float = 0.0,
) -> dict[str, Any]:
    """Closed-form multi-view ray-midpoint triangulation with depth & reprojection culling."""
    lengths = np.array([len(tr) for tr in tracks], dtype=np.int64)
    if not len(tracks) or not lengths.min():
        tracks = [tr for tr in tracks if tr]
        lengths = lengths[lengths > 0]
    if not tracks:
        return {
            "xyz": np.zeros((0, 3), dtype=np.float64),
            "reproj_err_px": np.zeros((0,), dtype=np.float64),
            "obs_count": np.zeros((0,), dtype=np.int32),
            "tracks": [],
        }
    obs = np.array([o for tr in tracks for o in tr], dtype=np.float64)
    kf, lens, uv = obs[:, 0].astype(np.int64), obs[:, 1].astype(np.int64), obs[:, 2:4]
    start = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    owner = np.repeat(np.arange(len(tracks)), lengths)

    rot = np.empty((len(obs), 3, 3), dtype=np.float64)
    trans = np.empty((len(obs), 3), dtype=np.float64)
    for lid, w2c in w2c_by_lens.items():
        sel = lens == lid
        rot[sel], trans[sel] = w2c[kf[sel], :3, :3], w2c[kf[sel], :3, 3]
    intr = _intrinsics_table(intrinsics_by_lens, lens)

    centres = -np.einsum("nji,nj->ni", rot, trans)
    rays = np.einsum("nji,nj->ni", rot, _unproject_kb_np(uv, intr))
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    proj = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    a = np.add.reduceat(proj, start, axis=0)
    b = np.add.reduceat(np.einsum("nij,nj->ni", proj, centres), start, axis=0)
    # A is symmetric and positive semi-definite, so its eigenvalues give the condition number.
    eig = np.linalg.eigvalsh(a)
    valid = eig[:, 0] * 1e6 >= eig[:, 2]
    a[~valid] = np.eye(3)
    xyz = np.linalg.solve(a, b[:, :, None])[:, :, 0]

    p_c = np.einsum("nij,nj->ni", rot, xyz[owner]) + trans
    dist = np.linalg.norm(p_c, axis=1)
    uv_hat, in_view = _project_kb_np(p_c, intr)
    err = np.hypot(*(uv_hat - uv).T)
    good = in_view & (dist >= min_depth_m) & (dist <= max_depth_m) & (err <= max_reproj_px)
    valid &= np.logical_and.reduceat(good, start)

    if min_parallax_deg > 0.0:
        # Reject a track only when all its ray pairs are narrower than min_parallax_deg.
        to_point = xyz[owner] - centres
        to_point /= np.maximum(np.linalg.norm(to_point, axis=1, keepdims=True), 1e-9)
        limit = math.cos(math.radians(float(min_parallax_deg)))
        for n in np.unique(lengths[valid & (lengths >= 2)]):
            idx = np.flatnonzero(valid & (lengths == n))
            v = to_point[start[idx][:, None] + np.arange(n)]
            valid[idx] = np.einsum("tik,tjk->tij", v, v).min(axis=(1, 2)) <= limit

    keep = np.flatnonzero(valid)
    return {
        "xyz": xyz[keep],
        "reproj_err_px": (np.add.reduceat(err, start) / lengths)[keep],
        "obs_count": lengths[keep].astype(np.int32),
        "tracks": [tracks[i] for i in keep],
    }


def evaluate_temporal_warp_mae(
    rgb0: np.ndarray,
    rgb1: np.ndarray,
    d0_m: np.ndarray,
    d1_m: np.ndarray,
    R_cw0: np.ndarray,
    t_cw0: np.ndarray,
    R_cw1: np.ndarray,
    t_cw1: np.ndarray,
    *,
    fov_deg: float = 190.0,
) -> dict[str, Any]:
    """Verify M2 temporal warp alignment using calibrated camera poses ``(R_cw0, t_cw0) -> (R_cw1, t_cw1)``."""
    R_1_from_0 = (R_cw1 @ R_cw0.T).astype(np.float32)
    t_1_from_0 = (t_cw1 - R_cw1 @ R_cw0.T @ t_cw0).astype(np.float32)
    res = warp_frame(rgb0, d0_m, R_1_from_0, t_1_from_0, fov_deg=fov_deg, depth_dst=d1_m, splat_radius_px=1)
    vm = res["valid_mask"]
    if np.any(vm):
        mae_unwarped = float(np.mean(np.abs(rgb0[vm].astype(np.float32) - rgb1[vm].astype(np.float32))))
        mae_warped = float(np.mean(np.abs(res["warped_rgb"][vm].astype(np.float32) - rgb1[vm].astype(np.float32))))
    else:
        mae_unwarped = mae_warped = 0.0
    return {
        "mae_unwarped_rgb": round(mae_unwarped, 3),
        "mae_warped_rgb": round(mae_warped, 3),
        "mae_delta_rgb": round(mae_warped - mae_unwarped, 3),
        "improved": mae_warped < mae_unwarped,
        "warp_stats": res["stats"],
    }
