"""(0,0) -> (1,0) rigid parallax warping, Z-buffer & disocclusion masks (M2.P3.2)."""
from __future__ import annotations

from typing import Any

import numpy as np

from d2m.depth.rays import build_fisheye_rays, project_fisheye, unproject_fisheye


def warp_frame(
    rgb_src: np.ndarray,
    depth_src: np.ndarray,
    R_src_to_dst: np.ndarray,
    T_src_to_dst: np.ndarray,
    *,
    fov_deg: float = 190.0,
    depth_dst: np.ndarray | None = None,
    consistency_tol_m: float = 0.5,
    splat_radius_px: int = 0,
) -> dict[str, Any]:
    """Warp a dual-fisheye source frame into a target camera pose ``X_dst = R @ X_src + T``.

    Uses exact Z-buffer resolution (closest radial depth wins) so foreground occluders
    never get overwritten by background points. Returns warped RGB, warped depth,
    ``valid_mask``, ``consistency_mask``, ``disocclusion_mask``, and summary ``stats``.
    """
    if rgb_src.shape[:2] != depth_src.shape[:2]:
        raise ValueError(f"RGB shape {rgb_src.shape[:2]} != depth shape {depth_src.shape[:2]}")
    h, w = depth_src.shape[:2]
    R = np.asarray(R_src_to_dst, dtype=np.float32)
    T = np.asarray(T_src_to_dst, dtype=np.float32).reshape(3)
    if R.shape != (3, 3):
        raise ValueError(f"R_src_to_dst must be (3,3), got {R.shape}")

    pts_src, src_valid = unproject_fisheye(depth_src, fov_deg=fov_deg)
    flat_pts = pts_src[src_valid]
    flat_rgb = rgb_src[src_valid]

    # Rigid transform: X_new = R X + T
    flat_dst = flat_pts @ R.T + T[None, :]
    uv, rad_dst, proj_valid = project_fisheye(flat_dst, w, h, fov_deg=fov_deg)

    u_i = np.rint(uv[proj_valid, 0]).astype(np.int32)
    v_i = np.rint(uv[proj_valid, 1]).astype(np.int32)
    r_v = rad_dst[proj_valid]
    c_v = flat_rgb[proj_valid]

    in_bounds = (u_i >= 0) & (u_i < w) & (v_i >= 0) & (v_i < h)
    u_i, v_i, r_v, c_v = u_i[in_bounds], v_i[in_bounds], r_v[in_bounds], c_v[in_bounds]

    # Z-buffer: paint farthest -> closest so closest radial depth wins cleanly
    order = np.argsort(-r_v)
    u_s, v_s, r_s, c_s = u_i[order], v_i[order], r_v[order], c_v[order]

    warped_rgb = np.zeros_like(rgb_src)
    warped_depth = np.full((h, w), np.inf, dtype=np.float32)

    if splat_radius_px <= 0:
        warped_rgb[v_s, u_s] = c_s
        warped_depth[v_s, u_s] = r_s
    else:
        for dy in range(-splat_radius_px, splat_radius_px + 1):
            for dx in range(-splat_radius_px, splat_radius_px + 1):
                if dx * dx + dy * dy > splat_radius_px * splat_radius_px:
                    continue
                uu = u_s + dx
                vv = v_s + dy
                m = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                # Only overwrite where closer
                cur = warped_depth[vv[m], uu[m]]
                closer = r_s[m] < cur
                u_upd = uu[m][closer]
                v_upd = vv[m][closer]
                warped_depth[v_upd, u_upd] = r_s[m][closer]
                warped_rgb[v_upd, u_upd] = c_s[m][closer]

    _, target_circle = build_fisheye_rays(w, h, fov_deg=fov_deg)
    valid_mask = np.isfinite(warped_depth) & target_circle
    warped_depth_out = np.where(valid_mask, warped_depth, 0.0).astype(np.float32)
    disocclusion_mask = target_circle & (~valid_mask)

    if depth_dst is not None:
        dd = np.asarray(depth_dst, dtype=np.float32)
        consistency_mask = valid_mask & np.isfinite(dd) & (np.abs(warped_depth_out - dd) <= consistency_tol_m)
    else:
        consistency_mask = np.zeros((h, w), dtype=bool)

    circle_px = int(np.sum(target_circle))
    valid_px = int(np.sum(valid_mask))
    disocc_px = int(np.sum(disocclusion_mask))
    cons_px = int(np.sum(consistency_mask))

    return {
        "warped_rgb": warped_rgb,
        "warped_depth": warped_depth_out,
        "valid_mask": valid_mask,
        "consistency_mask": consistency_mask,
        "disocclusion_mask": disocclusion_mask,
        "stats": {
            "circle_px": circle_px,
            "valid_px": valid_px,
            "valid_pct": round(100.0 * valid_px / max(1, circle_px), 2),
            "disocclusion_px": disocc_px,
            "disocclusion_pct": round(100.0 * disocc_px / max(1, circle_px), 2),
            "consistency_px": cons_px,
            "consistency_pct": round(100.0 * cons_px / max(1, valid_px), 2) if valid_px else 0.0,
        },
    }
