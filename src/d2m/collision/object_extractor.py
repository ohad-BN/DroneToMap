"""RANSAC planar wall separation & tight 2.5D OBB object extraction (M4.6).

Separates flat structural architecture (floor, ceiling, walls) from the cleaned collision voxel
grid using deterministic vectorized NumPy RANSAC, then clusters remaining solid non-planar
interior objects with 26-connected components and fits yaw-rotated 2.5D Oriented Bounding Boxes
(``cv2.minAreaRect`` + robust Z percentiles ``p5..p95``) exported as ``hitboxes.json``.

Zero heavy new dependencies — uses only ``numpy``, ``scipy``, and ``cv2``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from scipy import ndimage

from d2m.collision.hitboxes import HitboxItem, HitboxKind, HitboxesFile, load_hitboxes

PlaneKind = Literal["floor", "ceiling", "wall"]


@dataclass(frozen=True)
class StructuralPlane:
    """Single fitted plane ``n · x + d = 0`` in ENU meters."""

    normal: np.ndarray
    d: float
    kind: PlaneKind
    inlier_count: int


def _normalize_quat_wxyz(w: float, x: float, y: float, z: float) -> list[float]:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12 or not math.isfinite(n):
        return [1.0, 0.0, 0.0, 0.0]
    return [float(w / n), float(x / n), float(y / n), float(z / n)]


def extract_structural_planes(
    pts_enu: np.ndarray,
    *,
    max_planes: int = 12,
    dist_thresh_m: float = 0.14,
    min_inliers: int = 120,
    n_iters: int = 250,
    seed: int = 42,
) -> tuple[list[StructuralPlane], np.ndarray]:
    """Iteratively extract dominant flat structural planes (floor, ceiling, walls) via RANSAC.

    Enforces at most one dominant ``floor`` (lower Z quartile) and one dominant ``ceiling``
    (upper Z quartile) so horizontal cross-sections through walls/furniture cannot be
    misclassified as extra floors or ceilings.

    Returns ``(planes, residual_mask)`` where ``residual_mask`` is ``True`` for points that do
    **not** belong to any extracted structural plane.
    """
    pts = np.asarray(pts_enu, dtype=np.float64)
    n_pts = len(pts)
    residual_mask = np.ones((n_pts,), dtype=bool)
    if n_pts < max(min_inliers, 3):
        return [], residual_mask

    z_min = float(pts[:, 2].min())
    z_max = float(pts[:, 2].max())
    z_span = max(z_max - z_min, 1e-6)
    z_floor_max = z_min + 0.25 * z_span
    z_ceil_min = z_max - 0.25 * z_span
    has_floor = False
    has_ceiling = False
    rng = np.random.default_rng(seed)
    planes: list[StructuralPlane] = []
    batch_size = 50

    for _ in range(int(max_planes)):
        rem_idx = np.flatnonzero(residual_mask)
        if len(rem_idx) < min_inliers:
            break
        rem_pts = pts[rem_idx]
        # Subsample only for scoring speed when point cloud is very large; refine on full rem_pts
        if len(rem_pts) > 25_000:
            score_sub = rng.choice(len(rem_pts), size=25_000, replace=False)
            score_pts = rem_pts[score_sub]
            scale_est = len(rem_pts) / 25_000.0
        else:
            score_pts = rem_pts
            scale_est = 1.0

        best_count = -1
        best_normal: np.ndarray | None = None
        best_d = 0.0
        m = len(rem_pts)

        remaining_iters = int(n_iters)
        while remaining_iters > 0:
            b = min(batch_size, remaining_iters)
            remaining_iters -= b
            i0 = rng.integers(0, m, size=b)
            i1 = rng.integers(0, m, size=b)
            i2 = rng.integers(0, m, size=b)
            p0, p1, p2 = rem_pts[i0], rem_pts[i1], rem_pts[i2]
            normals = np.cross(p1 - p0, p2 - p0)
            norms = np.linalg.norm(normals, axis=1)
            valid = norms > 1e-6
            if not valid.any():
                continue
            normals = normals[valid] / norms[valid, None]
            p0 = p0[valid]
            ds = -np.sum(normals * p0, axis=1)

            # Allow vertical walls always; allow horizontal planes only while floor or ceiling is missing
            abs_nz = np.abs(normals[:, 2])
            is_wall = abs_nz < 0.25
            allow_horiz = not (has_floor and has_ceiling)
            if allow_horiz:
                is_horiz = abs_nz > 0.85
                # Rough plane Z check against lower/upper quartiles to avoid mid-height slices
                plane_z = -ds / np.where(abs_nz > 1e-6, normals[:, 2], 1.0)
                horiz_ok = is_horiz & (
                    ((not has_floor) & (plane_z <= z_floor_max))
                    | ((not has_ceiling) & (plane_z >= z_ceil_min))
                )
                struct_ok = is_wall | horiz_ok
            else:
                struct_ok = is_wall

            if not struct_ok.any():
                continue
            normals = normals[struct_ok]
            ds = ds[struct_ok]

            # Vectorized distance scoring: [B_valid, N_score]
            dists = np.abs(normals @ score_pts.T + ds[:, None])
            counts = np.sum(dists <= dist_thresh_m, axis=1)
            top = int(np.argmax(counts))
            if int(counts[top]) > best_count:
                best_count = int(counts[top])
                best_normal = normals[top].copy()
                best_d = float(ds[top])

        if best_normal is None or best_count * scale_est < min_inliers * 0.7:
            break

        # Evaluate full remaining point set and refine plane normal via PCA (SVD)
        inliers_local = np.abs(rem_pts @ best_normal + best_d) <= dist_thresh_m
        n_inliers = int(inliers_local.sum())
        if n_inliers < min_inliers:
            break

        inlier_pts = rem_pts[inliers_local]
        centroid = inlier_pts.mean(axis=0)
        centered = inlier_pts - centroid
        try:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            ref_n = vt[-1]
            ref_n /= max(float(np.linalg.norm(ref_n)), 1e-12)
            ref_d = -float(np.dot(ref_n, centroid))
            ref_inliers = np.abs(rem_pts @ ref_n + ref_d) <= dist_thresh_m
            if int(ref_inliers.sum()) >= n_inliers * 0.9:
                best_normal = ref_n
                best_d = ref_d
                inliers_local = ref_inliers
                n_inliers = int(inliers_local.sum())
        except np.linalg.LinAlgError:
            pass

        if n_inliers < min_inliers:
            break

        abs_nz = abs(float(best_normal[2]))
        if abs_nz > 0.85:
            plane_z = float(rem_pts[inliers_local, 2].mean())
            if not has_floor and plane_z <= z_floor_max:
                kind: PlaneKind = "floor"
                has_floor = True
            elif not has_ceiling and plane_z >= z_ceil_min:
                kind = "ceiling"
                has_ceiling = True
            else:
                continue
        elif abs_nz < 0.25:
            kind = "wall"
        else:
            break

        planes.append(
            StructuralPlane(
                normal=best_normal.astype(np.float64),
                d=float(best_d),
                kind=kind,
                inlier_count=n_inliers,
            )
        )
        residual_mask[rem_idx[inliers_local]] = False

    return planes, residual_mask


def fit_obb_25d(
    pts_enu: np.ndarray,
    *,
    box_id: str,
    label: str = "Obstacle",
    kind: HitboxKind = "obstacle",
    min_dim_m: float = 0.15,
) -> HitboxItem:
    """Fit a tight yaw-rotated 2.5D Oriented Bounding Box in ENU meters."""
    pts = np.asarray(pts_enu, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("pts_enu must be a non-empty (N, 3) array.")

    xy = pts[:, :2].astype(np.float32)
    if len(xy) >= 3:
        (cx, cy), (w, h), angle_deg = cv2.minAreaRect(xy)
    else:
        lo = xy.min(axis=0)
        hi = xy.max(axis=0)
        cx, cy = float((lo[0] + hi[0]) * 0.5), float((lo[1] + hi[1]) * 0.5)
        w, h = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        angle_deg = 0.0

    z_lo = float(np.percentile(pts[:, 2], 5))
    z_hi = float(np.percentile(pts[:, 2], 95))
    cz = 0.5 * (z_lo + z_hi)
    dz = max(z_hi - z_lo, float(min_dim_m))
    sx = max(float(w), float(min_dim_m))
    sy = max(float(h), float(min_dim_m))

    yaw_rad = math.radians(float(angle_deg))
    quat = _normalize_quat_wxyz(math.cos(yaw_rad * 0.5), 0.0, 0.0, math.sin(yaw_rad * 0.5))

    return HitboxItem(
        id=str(box_id),
        label=str(label),
        type="obb",
        kind=kind,
        center=[round(float(cx), 4), round(float(cy), 4), round(float(cz), 4)],
        size=[round(sx, 4), round(sy, 4), round(dz, 4)],
        quat_wxyz=[round(q, 6) for q in quat],
    )


def extract_object_obbs(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    *,
    max_planes: int = 12,
    plane_dist_m: float = 0.14,
    min_plane_inliers: int = 120,
    min_voxels: int = 15,
    min_height_m: float = 0.25,
    max_footprint_m: float = 10.0,
    min_volume_m3: float = 0.04,
    max_objects: int = 64,
    seed: int = 42,
) -> tuple[list[HitboxItem], dict[str, Any]]:
    """Separate structural planes from ``grid`` and extract non-planar object OBBs."""
    solid_idx = np.argwhere(grid)
    if len(solid_idx) == 0:
        return [], {
            "planes_found": 0,
            "wall_planes": 0,
            "floor_planes": 0,
            "ceiling_planes": 0,
            "objects_extracted": 0,
        }

    orig = np.asarray(origin, dtype=np.float64)
    pts_enu = (solid_idx.astype(np.float64) + 0.5) * float(voxel_m) + orig

    planes, residual_mask = extract_structural_planes(
        pts_enu,
        max_planes=max_planes,
        dist_thresh_m=plane_dist_m,
        min_inliers=min_plane_inliers,
        seed=seed,
    )

    res_grid = np.zeros_like(grid, dtype=bool)
    res_idx = solid_idx[residual_mask]
    if len(res_idx) > 0:
        res_grid[res_idx[:, 0], res_idx[:, 1], res_idx[:, 2]] = True

    labeled, num_features = ndimage.label(res_grid, structure=np.ones((3, 3, 3), dtype=np.uint8))
    candidates: list[tuple[float, np.ndarray]] = []
    if num_features > 0:
        slices = ndimage.find_objects(labeled)
        for comp_id, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            local_pts = np.argwhere(labeled[sl] == comp_id)
            if len(local_pts) < int(min_voxels):
                continue
            global_idx = local_pts + np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.int64)
            comp_pts = (global_idx.astype(np.float64) + 0.5) * float(voxel_m) + orig
            z_span = float(np.percentile(comp_pts[:, 2], 95) - np.percentile(comp_pts[:, 2], 5))
            if z_span < float(min_height_m):
                continue
            xy_span = comp_pts[:, :2].max(axis=0) - comp_pts[:, :2].min(axis=0)
            if float(max(xy_span[0], xy_span[1])) > float(max_footprint_m):
                continue
            vol_est = float(len(comp_pts)) * (float(voxel_m) ** 3)
            if vol_est < float(min_volume_m3):
                continue
            candidates.append((vol_est, comp_pts))

    candidates.sort(key=lambda item: item[0], reverse=True)
    candidates = candidates[: int(max_objects)]

    boxes: list[HitboxItem] = []
    for i, (_, comp_pts) in enumerate(candidates, start=1):
        boxes.append(
            fit_obb_25d(
                comp_pts,
                box_id=f"obj_{i:03d}",
                label=f"Obstacle {i}",
                kind="obstacle",
                min_dim_m=max(0.15, float(voxel_m) * 0.8),
            )
        )

    summary = {
        "planes_found": len(planes),
        "wall_planes": sum(1 for p in planes if p.kind == "wall"),
        "floor_planes": sum(1 for p in planes if p.kind == "floor"),
        "ceiling_planes": sum(1 for p in planes if p.kind == "ceiling"),
        "objects_extracted": len(boxes),
    }
    return boxes, summary


def merge_with_existing_hitboxes(
    extracted: list[HitboxItem],
    existing_path: Path | None,
) -> HitboxesFile:
    """Preserve manual / ``nofly`` hitboxes while replacing auto-extracted ``obj_*`` boxes."""
    kept: list[HitboxItem] = []
    if existing_path is not None and existing_path.is_file():
        try:
            prev = load_hitboxes(existing_path)
            for b in prev.boxes:
                if b.kind == "nofly" or not b.id.startswith("obj_"):
                    kept.append(b)
        except Exception:
            kept = []
    return HitboxesFile(boxes=[*kept, *extracted])
