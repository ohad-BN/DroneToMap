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


def _unproject_kb_np(
    u: float,
    v: float,
    f: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    k3: float = 0.0,
    k4: float = 0.0,
    n_iters: int = 8,
) -> np.ndarray:
    dx = (u - cx) / f
    dy = (v - cy) / f
    theta_d = math.hypot(dx, dy)
    if theta_d < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    theta = theta_d
    for _ in range(n_iters):
        t2 = theta * theta
        t4 = t2 * t2
        t6 = t4 * t2
        t8 = t4 * t4
        poly = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - theta_d
        dpoly = 1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8
        theta -= poly / (dpoly if abs(dpoly) > 1e-6 else 1.0)
    dir_x = dx / theta_d
    dir_y = dy / theta_d
    sin_t = math.sin(theta)
    cos_t = math.cos(theta)
    rx, ry, rz = sin_t * dir_x, sin_t * dir_y, cos_t
    inv_n = 1.0 / max(math.sqrt(rx * rx + ry * ry + rz * rz), 1e-12)
    return np.array([rx * inv_n, ry * inv_n, rz * inv_n], dtype=np.float64)


def _project_kb_np(
    p_c: np.ndarray,
    f: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    k3: float = 0.0,
    k4: float = 0.0,
    max_theta_rad: float = math.radians(105.0),
) -> tuple[float, float, bool]:
    x = float(p_c[0])
    y = float(p_c[1])
    z = float(p_c[2])
    r_xy = math.hypot(x, y)
    radial = math.sqrt(x * x + y * y + z * z)
    if not math.isfinite(radial) or radial <= 1e-4:
        return 0.0, 0.0, False
    theta = math.atan2(r_xy, z)
    if theta > max_theta_rad:
        return 0.0, 0.0, False
    t2 = theta * theta
    t4 = t2 * t2
    theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t4 * t2 + k4 * t4 * t4)
    if r_xy < 1e-12:
        ux = uy = 0.0
    else:
        ux = x / r_xy
        uy = y / r_xy
    rad_px = f * theta_d
    return cx + rad_px * ux, cy + rad_px * uy, True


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
    landmarks_xyz: list[np.ndarray] = []
    landmarks_reproj: list[float] = []
    landmarks_obs_count: list[int] = []
    kept_tracks: list[list[tuple[int, int, float, float]]] = []

    eye3 = np.eye(3, dtype=np.float64)

    for tr in tracks:
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)
        obs_cams: list[tuple[np.ndarray, np.ndarray, dict[str, float], float, float]] = []

        for kf_pos, lens_id, u, v in tr:
            T_cw = w2c_by_lens[lens_id][kf_pos]
            R_cw = T_cw[:3, :3]
            t_cw = T_cw[:3, 3]
            intr = intrinsics_by_lens[lens_id]

            ray_c = _unproject_kb_np(
                float(u), float(v),
                float(intr["f"]), float(intr["cx"]), float(intr["cy"]),
                float(intr.get("k1", 0.0)), float(intr.get("k2", 0.0)),
                float(intr.get("k3", 0.0)), float(intr.get("k4", 0.0)),
            )

            o_w = -(R_cw.T @ t_cw)
            d_w = R_cw.T @ ray_c
            d_w = d_w / max(float(np.linalg.norm(d_w)), 1e-12)
            P = eye3 - np.outer(d_w, d_w)
            A += P
            b += P @ o_w
            obs_cams.append((R_cw, t_cw, intr, float(u), float(v)))

        cond = float(np.linalg.cond(A))
        if not math.isfinite(cond) or cond > 1e6:
            continue
        try:
            X = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(X)):
            continue

        errs: list[float] = []
        valid = True
        unit_vecs: list[np.ndarray] = []
        for R_cw, t_cw, intr, u, v in obs_cams:
            p_c = R_cw @ X + t_cw
            dist = float(np.linalg.norm(p_c))
            if dist < min_depth_m or dist > max_depth_m:
                valid = False
                break
            up, vp, p_ok = _project_kb_np(
                p_c,
                float(intr["f"]), float(intr["cx"]), float(intr["cy"]),
                float(intr.get("k1", 0.0)), float(intr.get("k2", 0.0)),
                float(intr.get("k3", 0.0)), float(intr.get("k4", 0.0)),
            )
            if not p_ok:
                valid = False
                break
            err = math.hypot(up - u, vp - v)
            if err > max_reproj_px:
                valid = False
                break
            errs.append(err)
            if min_parallax_deg > 0.0:
                o_w = -(R_cw.T @ t_cw)
                vec = X - o_w
                vn = float(np.linalg.norm(vec))
                if vn > 1e-9:
                    unit_vecs.append(vec / vn)

        if valid and min_parallax_deg > 0.0 and len(unit_vecs) >= 2:
            cos_thresh = math.cos(math.radians(float(min_parallax_deg)))
            # Reject track only when all ray pairs are narrower than min_parallax_deg.
            min_cos = 1.0
            for i_u in range(len(unit_vecs)):
                for j_u in range(i_u + 1, len(unit_vecs)):
                    c = float(np.dot(unit_vecs[i_u], unit_vecs[j_u]))
                    if c < min_cos:
                        min_cos = c
            if min_cos > cos_thresh:
                valid = False

        if valid and errs:
            landmarks_xyz.append(X)
            landmarks_reproj.append(float(np.mean(errs)))
            landmarks_obs_count.append(len(tr))
            kept_tracks.append(tr)

    if landmarks_xyz:
        xyz = np.vstack(landmarks_xyz).astype(np.float64)
        reproj = np.asarray(landmarks_reproj, dtype=np.float64)
        counts = np.asarray(landmarks_obs_count, dtype=np.int32)
    else:
        xyz = np.zeros((0, 3), dtype=np.float64)
        reproj = np.zeros((0,), dtype=np.float64)
        counts = np.zeros((0,), dtype=np.int32)

    return {
        "xyz": xyz,
        "reproj_err_px": reproj,
        "obs_count": counts,
        "tracks": kept_tracks,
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
