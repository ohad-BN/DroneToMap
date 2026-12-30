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

from d2m.collision.hitboxes import HitboxesFile, HitboxItem, HitboxKind, load_hitboxes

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


def _point_to_obb_min_dist(points_enu: np.ndarray, box: HitboxItem) -> float:
    """Minimum Euclidean distance from any point in ``points_enu`` to an AABB/OBB."""
    if len(points_enu) == 0:
        return float("inf")
    c = np.asarray(box.center, dtype=np.float64)
    half = np.asarray(box.size, dtype=np.float64) * 0.5
    rel = points_enu - c[None, :]
    if box.type == "obb" and box.quat_wxyz:
        w, x, y, z = (float(v) for v in box.quat_wxyz)
        n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
        w, x, y, z = w / n, -x / n, -y / n, -z / n  # inverse rotation
        rot = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        local = rel @ rot.T
    else:
        local = rel
    clamped = np.clip(local, -half[None, :], half[None, :])
    dists = np.linalg.norm(local - clamped, axis=1)
    return float(dists.min())


def _sample_obb_interior_free_fraction(
    box: HitboxItem,
    esdf: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
) -> float:
    """Sample points inside ``box`` and return the fraction with ``esdf > +voxel_m`` (free air)."""
    c = np.asarray(box.center, dtype=np.float64)
    half = np.asarray(box.size, dtype=np.float64) * 0.5
    nx = max(2, min(9, int(math.ceil(box.size[0] / max(voxel_m, 0.1)))))
    ny = max(2, min(9, int(math.ceil(box.size[1] / max(voxel_m, 0.1)))))
    nz = max(2, min(9, int(math.ceil(box.size[2] / max(voxel_m, 0.1)))))
    gx = np.linspace(-half[0] * 0.85, half[0] * 0.85, nx)
    gy = np.linspace(-half[1] * 0.85, half[1] * 0.85, ny)
    gz = np.linspace(-half[2] * 0.85, half[2] * 0.85, nz)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    local = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)

    if box.type == "obb" and box.quat_wxyz:
        w, x, y, z = (float(v) for v in box.quat_wxyz)
        n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
        w, x, y, z = w / n, x / n, y / n, z / n
        rot = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        world = local @ rot.T + c[None, :]
    else:
        world = local + c[None, :]

    dims = np.array(esdf.shape, dtype=np.int64)
    idx = np.floor((world - np.asarray(origin, dtype=np.float64)) / float(voxel_m)).astype(np.int64)
    valid = ((idx >= 0) & (idx < dims)).all(axis=1)
    if not valid.any():
        return 0.0
    iv = idx[valid]
    vals = esdf[iv[:, 0], iv[:, 1], iv[:, 2]]
    return float((vals > float(voxel_m)).mean())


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
    path_xyz: np.ndarray | None = None,
    esdf: np.ndarray | None = None,
    min_solidity: float = 0.28,
    max_object_dim_m: float = 3.5,
    max_free_fraction: float = 0.05,
    path_clearance_m: float = 0.35,
) -> tuple[list[HitboxItem], dict[str, Any]]:
    """Separate structural planes from ``grid`` and extract non-planar, hallway-safe object OBBs.

    Auto-extracted OBBs must pass 4 hard physical gates (M4.7):
      1. **Path clearance**: minimum distance to ``path_xyz`` >= ``path_clearance_m``.
      2. **Free-space purity**: interior fraction with ``esdf > +voxel_m`` < ``max_free_fraction``.
      3. **Solidity / fill ratio**: solid voxels / OBB voxel volume >= ``min_solidity``.
      4. **Physical size cap**: ``max(size_x, size_y, size_z) <= max_object_dim_m``.
    """
    solid_idx = np.argwhere(grid)
    empty_summary = {
        "planes_found": 0,
        "wall_planes": 0,
        "floor_planes": 0,
        "ceiling_planes": 0,
        "objects_extracted": 0,
        "rejected_path": 0,
        "rejected_hollow": 0,
        "rejected_free_space": 0,
        "rejected_size": 0,
    }
    if len(solid_idx) == 0:
        return [], empty_summary

    orig = np.asarray(origin, dtype=np.float64)
    pts_enu = (solid_idx.astype(np.float64) + 0.5) * float(voxel_m) + orig
    path_arr = np.asarray(path_xyz, dtype=np.float64) if path_xyz is not None and len(path_xyz) > 0 else None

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

    rejected_path = 0
    rejected_hollow = 0
    rejected_free_space = 0
    rejected_size = 0

    labeled, num_features = ndimage.label(res_grid, structure=np.ones((3, 3, 3), dtype=np.uint8))
    candidates: list[tuple[float, HitboxItem]] = []
    if num_features > 0:
        slices = ndimage.find_objects(labeled)
        vox_vol = float(voxel_m) ** 3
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
                rejected_size += 1
                continue
            vol_est = float(len(comp_pts)) * vox_vol
            if vol_est < float(min_volume_m3):
                continue

            obb = fit_obb_25d(
                comp_pts,
                box_id="obj_tmp",
                label="Obstacle",
                kind="obstacle",
                min_dim_m=max(0.15, float(voxel_m) * 0.8),
            )

            # Gate 4: Physical size cap (structural walls belong to TSDF mesh, not obstacle OBBs)
            if max(obb.size) > float(max_object_dim_m):
                rejected_size += 1
                continue

            # Gate 3: Solidity / fill ratio (reject hollow L-shaped hallway corners)
            obb_vol = max(obb.size[0] * obb.size[1] * obb.size[2], 1e-6)
            solidity = vol_est / obb_vol
            if solidity < float(min_solidity):
                rejected_hollow += 1
                continue

            # Gate 1: Strict flight-path clearance (never wrap a box across flown hallway air)
            if path_arr is not None:
                if _point_to_obb_min_dist(path_arr, obb) < float(path_clearance_m):
                    rejected_path += 1
                    continue

            # Gate 2: ESDF free-space purity (reject boxes filled with carved positive hallway air)
            if esdf is not None:
                free_frac = _sample_obb_interior_free_fraction(obb, esdf, orig, float(voxel_m))
                if free_frac >= float(max_free_fraction):
                    rejected_free_space += 1
                    continue

            candidates.append((vol_est, obb))

    candidates.sort(key=lambda item: item[0], reverse=True)
    candidates = candidates[: int(max_objects)]

    boxes: list[HitboxItem] = [
        obb.model_copy(update={"id": f"obj_{i:03d}", "label": f"Obstacle {i}"})
        for i, (_, obb) in enumerate(candidates, start=1)
    ]

    summary = {
        "planes_found": len(planes),
        "wall_planes": sum(1 for p in planes if p.kind == "wall"),
        "floor_planes": sum(1 for p in planes if p.kind == "floor"),
        "ceiling_planes": sum(1 for p in planes if p.kind == "ceiling"),
        "objects_extracted": len(boxes),
        "rejected_path": rejected_path,
        "rejected_hollow": rejected_hollow,
        "rejected_free_space": rejected_free_space,
        "rejected_size": rejected_size,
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
