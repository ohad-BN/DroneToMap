"""Semantic Tactical Minimap generator (M4.9).

Transforms cleaned TSDF/ESDF (or legacy voxel occupancy) geometry into a crisp, multi-floor
tactical top-down blueprint (``tactical_map.json``) designed for the teal / charcoal / white
palette:
  - Exterior / unseen backdrop: ``#5b7065``
  - Playable outdoor ground:    ``#2c3330``
  - Indoor rooms (ceiling):     ``#3b6973``
  - Solid wall core / outline:  ``#1f2523`` / ``#f4f7f6``
  - Doorways / wall openings:   dashed ``#d8e8e4``
  - Trees & poles / columns:    crisp circles (``poles[]``, ``trees[]``)
  - Cars / vehicles:            minimal oriented rectangles (``cars[]``)
  - Clutter (desk / chair / table / sofa / person / monitor / trash can): **suppressed**

Runs **100% on CPU** by default (cross-OS, `< 1.5 s`, `0 MB VRAM`), with an optional local
``OWLv2`` pass (``--semantic-ai``, sequential unload `< 2,500 MB VRAM``) reusing pose helpers
from ``d2m.collision.semantic_labeler``.
"""
from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from d2m.collision.semantic_labeler import (
    _look_rotation_from_forward,
    _quat_wxyz_to_rot,
)
from d2m.collision.tsdf_esdf import ESDF_GRID_FILE, ESDF_META_FILE, decode_esdf_grid
from d2m.collision.voxel_grid import decode_collision_grid

TACTICAL_MAP_FILE = "tactical_map.json"
PALETTE_ID = "teal_charcoal_white_v1"

KEEP_LABELS: tuple[str, ...] = (
    "car",
    "truck",
    "van",
    "tree",
    "pole",
    "street lamp",
    "door",
    "doorway",
)
SUPPRESS_LABELS: tuple[str, ...] = (
    "desk",
    "chair",
    "table",
    "office chair",
    "sofa",
    "couch",
    "person",
    "pedestrian",
    "monitor",
    "trash can",
)
ALL_TACTICAL_LABELS: list[str] = [*KEEP_LABELS, *SUPPRESS_LABELS]

_PALETTE_BGR = {
    "exterior": (101, 112, 91),   # #5b7065
    "outdoor": (48, 51, 44),      # #2c3330
    "indoor": (115, 105, 59),     # #3b6973
    "wall_fill": (35, 37, 31),    # #1f2523
    "outline": (246, 247, 244),   # #f4f7f6
    "door": (228, 232, 216),      # #d8e8e4
    "pole_fill": (45, 48, 38),    # #26302d
    "tree_fill": (86, 101, 69),   # #456556
    "car_fill": (61, 65, 55),     # #37413d
    "drone": (48, 194, 242),      # #f2c230
}


@dataclass(frozen=True)
class SemanticHit3D:
    """Single ray-casted 2D semantic detection in ENU meters."""

    label: str
    score: float
    pos_enu: tuple[float, float, float]
    est_radius_m: float


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(raw)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_tactical_map(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_tactical_map(payload: dict[str, Any], path: Path | str) -> Path:
    return _atomic_write_json(Path(path), payload)


def detect_floors(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    path_xyz: np.ndarray | None = None,
    *,
    min_separation_m: float = 2.2,
    min_peak_ratio: float = 0.05,
) -> list[tuple[float, float]]:
    """Detect distinct building floor intervals ``[(floor_z, ceil_z), ...]`` ascending by elevation."""
    nx, ny, nz = (int(d) for d in grid.shape)
    orig_z = float(origin[2])
    default_floor = (
        float(np.percentile(path_xyz[:, 2], 15)) - 1.4
        if path_xyz is not None and len(path_xyz) > 0
        else orig_z
    )
    if nx == 0 or ny == 0 or nz < 3:
        return [(round(default_floor, 3), round(default_floor + 3.0, 3))]

    # Floor-like voxels: solid cell with free cell immediately above it
    floor_surf = grid[:, :, :-1] & ~grid[:, :, 1:]
    counts = floor_surf.sum(axis=(0, 1)).astype(np.float64)
    total = float(counts.sum())
    if total < 20.0:
        return [(round(default_floor, 3), round(default_floor + 3.0, 3))]

    # Smooth histogram across ~0.3 m window
    sigma_bins = max(0.8, 0.15 / max(voxel_m, 0.05))
    smooth = ndimage.gaussian_filter1d(counts, sigma=sigma_bins)
    min_dist_bins = max(3, int(round(min_separation_m / max(voxel_m, 0.05))))
    max_val = float(smooth.max())
    if max_val <= 1e-6:
        return [(round(default_floor, 3), round(default_floor + 3.0, 3))]

    # Local maxima selection with greedy non-max suppression
    cand_k: list[int] = []
    for k in range(len(smooth)):
        lo = max(0, k - 1)
        hi = min(len(smooth), k + 2)
        if smooth[k] >= float(smooth[lo:hi].max()) and smooth[k] >= max(3.0, total * min_peak_ratio * 0.15):
            cand_k.append(k)
    cand_k.sort(key=lambda k: float(smooth[k]), reverse=True)

    # Reject peaks whose 0.6 m neighborhood contains less than min_peak_ratio of horizontal area
    band = max(1, int(round(0.30 / max(voxel_m, 0.05))))
    chosen: list[int] = []
    for k in cand_k:
        if any(abs(k - c) < min_dist_bins for c in chosen):
            continue
        mass = float(counts[max(0, k - band) : min(len(counts), k + band + 1)].sum())
        if mass / total < min_peak_ratio and len(chosen) > 0:
            continue
        # Require path proximity or substantial area when multiple floors exist
        if mass / total < 0.08 and len(chosen) > 0:
            fz_c = orig_z + (k + 0.5) * voxel_m
            if path_xyz is None or len(path_xyz) == 0:
                continue
            if not ((path_xyz[:, 2] >= fz_c + 0.3) & (path_xyz[:, 2] <= fz_c + 2.8)).any():
                continue
        chosen.append(k)

    if not chosen:
        chosen = [int(np.argmax(smooth))]
    chosen.sort()

    floor_zs = [orig_z + (k + 0.5) * voxel_m for k in chosen]
    # Filter spurious smeared boundary sheets far below/above the flight path
    if path_xyz is not None and len(path_xyz) > 0:
        min_path_z = float(path_xyz[:, 2].min())
        max_path_z = float(path_xyz[:, 2].max())
        kept_zs = [fz for fz in floor_zs if (min_path_z - 3.2) <= fz <= (max_path_z - 0.4)]
        if kept_zs:
            floor_zs = kept_zs
        else:
            floor_zs = [float(np.percentile(path_xyz[:, 2], 15)) - 1.4]

    intervals: list[tuple[float, float]] = []
    for i, fz in enumerate(floor_zs):
        if i + 1 < len(floor_zs):
            cz = floor_zs[i + 1] - 0.10
        else:
            cz = fz + 3.0
        intervals.append((round(fz, 3), round(max(fz + 2.2, cz), 3)))
    return intervals


def _contours_to_world_polys(
    mask_u8: np.ndarray,
    origin_xy: np.ndarray,
    voxel_m: float,
    *,
    eps_m: float,
    min_area_cells: float,
) -> list[list[list[float]]]:
    """Vectorize a boolean XY mask ``[nx, ny]`` into simplified world ENU polygons."""
    if not mask_u8.any():
        return []
    # Transpose so image X = ENU X (axis 0), image Y = ENU Y (axis 1)
    img = np.ascontiguousarray(mask_u8.T)
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    eps_px = max(0.8, float(eps_m) / max(voxel_m, 0.05))
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    polys: list[list[list[float]]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area_cells:
            continue
        approx = cv2.approxPolyDP(cnt, eps_px, closed=True)
        if len(approx) < 3:
            continue
        pts = [
            [round(ox + (float(p[0][0]) + 0.5) * voxel_m, 3), round(oy + (float(p[0][1]) + 0.5) * voxel_m, 3)]
            for p in approx
        ]
        polys.append(pts)
    return polys


def _snap_dominant_angle_segments(
    polys: list[list[list[float]]],
    *,
    snap_deg: float = 7.0,
) -> tuple[list[list[list[float]]], list[list[float]]]:
    """Estimate dominant room axis and snap nearly-parallel/orthogonal edges for crisp walls."""
    raw_segs: list[tuple[np.ndarray, np.ndarray, float]] = []
    angles: list[float] = []
    weights: list[float] = []
    for poly in polys:
        n = len(poly)
        for i in range(n):
            a = np.asarray(poly[i], dtype=np.float64)
            b = np.asarray(poly[(i + 1) % n], dtype=np.float64)
            d = b - a
            ln = float(np.linalg.norm(d))
            if ln < 0.25:
                continue
            raw_segs.append((a, b, ln))
            ang = math.degrees(math.atan2(d[1], d[0])) % 90.0
            angles.append(ang)
            weights.append(ln)

    if not raw_segs:
        return polys, []

    hist, edges = np.histogram(angles, bins=90, range=(0.0, 90.0), weights=weights)
    dom_deg = 0.5 * (float(edges[int(np.argmax(hist))]) + float(edges[int(np.argmax(hist)) + 1]))
    dom_rad = math.radians(dom_deg)
    ca, sa = math.cos(-dom_rad), math.sin(-dom_rad)
    ica, isa = math.cos(dom_rad), math.sin(dom_rad)
    snap_rad = math.radians(snap_deg)

    snapped_segs: list[list[float]] = []
    for a, b, ln in raw_segs:
        d = b - a
        # Rotate direction into dominant frame
        dx = d[0] * ca - d[1] * sa
        dy = d[0] * sa + d[1] * ca
        ang = math.atan2(dy, dx)
        nearest = round(ang / (math.pi * 0.5)) * (math.pi * 0.5)
        if abs(ang - nearest) <= snap_rad:
            mid = 0.5 * (a + b)
            half_l = 0.5 * ln
            udx, udy = math.cos(nearest), math.sin(nearest)
            wdx = udx * ica - udy * isa
            wdy = udx * isa + udy * ica
            p1 = mid - half_l * np.array([wdx, wdy])
            p2 = mid + half_l * np.array([wdx, wdy])
        else:
            p1, p2 = a, b
        snapped_segs.append(
            [round(float(p1[0]), 3), round(float(p1[1]), 3), round(float(p2[0]), 3), round(float(p2[1]), 3)]
        )
    return polys, snapped_segs


def _detect_doors_from_segments(
    segments: list[list[float]],
    wall_slice: np.ndarray,
    seen_mask: np.ndarray,
    origin_xy: np.ndarray,
    voxel_m: float,
    *,
    esdf_slice: np.ndarray | None = None,
    min_width_m: float = 0.65,
    max_width_m: float = 1.45,
) -> list[dict[str, float]]:
    """Detect doorway openings as free-air gaps between collinear wall segment endpoints."""
    if len(segments) < 2:
        return []
    nx, ny = wall_slice.shape
    ox, oy = float(origin_xy[0]), float(origin_xy[1])

    # Collect (segment_idx, endpoint_xy, outward_dir_xy)
    endpoints: list[tuple[int, np.ndarray, np.ndarray]] = []
    for si, (x1, y1, x2, y2) in enumerate(segments):
        p1 = np.array([x1, y1], dtype=np.float64)
        p2 = np.array([x2, y2], dtype=np.float64)
        d = p2 - p1
        ln = float(np.linalg.norm(d))
        if ln < 0.70:
            continue
        u = d / ln
        endpoints.append((si, p1, -u))
        endpoints.append((si, p2, u))

    doors: list[dict[str, float]] = []
    seen_midpoints: list[np.ndarray] = []
    cos_align = math.cos(math.radians(18.0))

    for i in range(len(endpoints)):
        si, pa, da = endpoints[i]
        for j in range(i + 1, len(endpoints)):
            sj, pb, db = endpoints[j]
            if si == sj:
                continue
            # Opposing collinear wall ends facing each other across the gap
            if float(np.dot(da, db)) > -cos_align:
                continue
            gap_vec = pb - pa
            width = float(np.linalg.norm(gap_vec))
            if width < min_width_m or width > max_width_m:
                continue
            gap_dir = gap_vec / width
            if float(np.dot(gap_dir, da)) < cos_align:
                continue

            mid = 0.5 * (pa + pb)
            if any(float(np.linalg.norm(mid - prev)) < 0.85 for prev in seen_midpoints):
                continue

            gi = int(math.floor((mid[0] - ox) / voxel_m))
            gj = int(math.floor((mid[1] - oy) / voxel_m))
            if not (0 <= gi < nx and 0 <= gj < ny):
                continue
            if not seen_mask[gi, gj]:
                continue
            if wall_slice[gi, gj]:
                continue
            if esdf_slice is not None and float(esdf_slice[gi, gj]) <= 0.05:
                continue

            seen_midpoints.append(mid)
            doors.append(
                {
                    "x": round(float(mid[0]), 3),
                    "y": round(float(mid[1]), 3),
                    "angle_rad": round(math.atan2(gap_vec[1], gap_vec[0]), 4),
                    "width_m": round(width, 3),
                }
            )
            if len(doors) >= 64:
                return doors
    return doors


def _extract_circular_poles(
    wall_slice: np.ndarray,
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    floor_z: float,
    *,
    min_diam_m: float = 0.25,
    max_diam_m: float = 2.50,
    min_height_m: float = 1.60,
    min_circularity: float = 0.55,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Identify tall compact circular columns/poles from ``wall_slice`` and remove them from walls."""
    labeled, n_comp = ndimage.label(wall_slice, structure=np.ones((3, 3), dtype=np.uint8))
    if n_comp == 0:
        return [], wall_slice.copy()

    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    k_lo = max(0, int(math.floor((floor_z + 0.35 - oz) / voxel_m)))
    k_hi = min(grid.shape[2], int(math.ceil((floor_z + 2.35 - oz) / voxel_m)))

    cleaned = wall_slice.copy()
    poles: list[dict[str, Any]] = []
    slices = ndimage.find_objects(labeled)

    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        comp_mask = labeled[sl] == cid
        area_cells = int(comp_mask.sum())
        if area_cells < 2:
            continue
        dx_m = (sl[0].stop - sl[0].start) * voxel_m
        dy_m = (sl[1].stop - sl[1].start) * voxel_m
        diam_m = max(dx_m, dy_m)
        if diam_m < min_diam_m or diam_m > max_diam_m:
            continue
        aspect = min(dx_m, dy_m) / max(diam_m, 1e-4)
        if aspect < 0.45:
            continue

        # Circularity via cv2 contour on padded binary mask
        pad = np.pad(comp_mask.astype(np.uint8), 1)
        cnts, _ = cv2.findContours(pad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        perim = float(cv2.arcLength(cnt, True))
        area_cv = float(cv2.contourArea(cnt))
        # Tiny 2x2 blobs have low cv2 polygon area; allow compact square-ish pillars >= 4 cells
        if area_cells <= 4:
            circ = 0.80 if aspect >= 0.5 else 0.0
        else:
            circ = (4.0 * math.pi * area_cv) / max(perim * perim, 1e-6)
        if circ < min_circularity:
            continue

        # Check vertical continuity >= min_height_m so desks/chairs/boxes are NEVER turned into poles
        sub_3d = grid[sl[0], sl[1], k_lo:k_hi]
        if sub_3d.size == 0:
            continue
        z_hits = np.flatnonzero((sub_3d & comp_mask[:, :, None]).any(axis=(0, 1)))
        if len(z_hits) == 0:
            continue
        height_m = (int(z_hits.max()) - int(z_hits.min()) + 1) * voxel_m
        if height_m < min_height_m:
            continue

        local_idx = np.argwhere(comp_mask)
        cx_i = float(sl[0].start) + float(local_idx[:, 0].mean()) + 0.5
        cy_j = float(sl[1].start) + float(local_idx[:, 1].mean()) + 0.5
        r_est = max(0.16, math.sqrt((area_cells * voxel_m * voxel_m) / math.pi))
        poles.append(
            {
                "x": round(ox + cx_i * voxel_m, 3),
                "y": round(oy + cy_j * voxel_m, 3),
                "r": round(min(1.25, r_est), 3),
                "source": "geom",
            }
        )
        cleaned[sl][comp_mask] = False

    return poles, cleaned


def _cluster_2d_points(pts_xy: np.ndarray, radius_m: float) -> list[np.ndarray]:
    if len(pts_xy) == 0:
        return []
    used = np.zeros(len(pts_xy), dtype=bool)
    clusters: list[np.ndarray] = []
    for i in range(len(pts_xy)):
        if used[i]:
            continue
        used[i] = True
        members = [i]
        queue = [i]
        while queue:
            cur = queue.pop()
            dists = np.linalg.norm(pts_xy - pts_xy[cur][None, :], axis=1)
            nbs = np.flatnonzero((~used) & (dists <= radius_m))
            for nb in nbs:
                used[nb] = True
                members.append(int(nb))
                queue.append(int(nb))
        clusters.append(pts_xy[np.asarray(members, dtype=np.int64)])
    return clusters


def project_semantic_hits_to_map(
    hits: list[SemanticHit3D],
    floor_z: float,
    ceil_z: float,
    wall_slice: np.ndarray,
    origin_xy: np.ndarray,
    voxel_m: float,
    *,
    suppress_min_score: float = 0.25,
) -> dict[str, Any]:
    """Fold ray-casted 3D semantic hits onto one floor layer (pure CPU, unit-testable).

    - ``car`` / ``truck`` / ``van`` -> minimal oriented rectangle in ``cars[]``
    - ``tree`` -> circle in ``trees[]``
    - ``pole`` / ``street lamp`` -> circle in ``poles[]``
    - ``door`` / ``doorway`` -> hint points in ``door_hints``
    - ``desk`` / ``chair`` / ``table`` / ``sofa`` / ``person`` / ``monitor`` / ``trash can``
      -> ``suppress_mask`` erasing non-structural clutter blobs from ``wall_slice``.
    """
    nx, ny = wall_slice.shape
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    keep_band = [h for h in hits if (floor_z - 0.5) <= h.pos_enu[2] <= (ceil_z + 0.5)]

    suppress_votes = np.zeros((nx, ny), dtype=np.int32)
    suppress_strong = np.zeros((nx, ny), dtype=bool)
    car_pts: list[tuple[float, float]] = []
    tree_pts: list[tuple[float, float, float]] = []
    pole_pts: list[tuple[float, float, float]] = []
    door_hints: list[tuple[float, float]] = []

    suppress_set = set(SUPPRESS_LABELS)
    for h in keep_band:
        lbl = h.label.strip().lower()
        x, y, _ = h.pos_enu
        if lbl in suppress_set and h.score >= suppress_min_score:
            r_px = max(1, int(math.ceil(max(0.35, h.est_radius_m) / max(voxel_m, 0.05))))
            ci = int(math.floor((x - ox) / voxel_m))
            cj = int(math.floor((y - oy) / voxel_m))
            if 0 <= ci < nx and 0 <= cj < ny:
                y0, y1 = max(0, ci - r_px), min(nx, ci + r_px + 1)
                x0, x1 = max(0, cj - r_px), min(ny, cj + r_px + 1)
                suppress_votes[y0:y1, x0:x1] += 1
                if h.score >= 0.45:
                    suppress_strong[y0:y1, x0:x1] = True
        elif lbl in ("car", "truck", "van") and h.score >= 0.25:
            car_pts.append((x, y))
        elif lbl == "tree" and h.score >= 0.25:
            tree_pts.append((x, y, min(2.2, max(0.45, h.est_radius_m))))
        elif lbl in ("pole", "street lamp") and h.score >= 0.25:
            pole_pts.append((x, y, min(0.45, max(0.16, h.est_radius_m))))
        elif lbl in ("door", "doorway") and h.score >= 0.25:
            door_hints.append((x, y))

    suppress_mask = (suppress_votes >= 2) | suppress_strong
    cleaned = wall_slice.copy()
    suppressed_cells = 0
    if suppress_mask.any() and cleaned.any():
        labeled, n_comp = ndimage.label(cleaned, structure=np.ones((3, 3), dtype=np.uint8))
        if n_comp > 0:
            slices = ndimage.find_objects(labeled)
            for cid, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                comp = labeled[sl] == cid
                area = int(comp.sum())
                # Never erase giant continuous architectural walls (>= 40 cells)
                if area >= 40:
                    continue
                cov = float((comp & suppress_mask[sl]).sum()) / max(area, 1)
                if cov >= 0.60:
                    cleaned[sl][comp] = False
                    suppressed_cells += area

    cars: list[dict[str, float]] = []
    for cl in _cluster_2d_points(np.asarray(car_pts, dtype=np.float64) if car_pts else np.empty((0, 2)), 2.5):
        if len(cl) >= 3:
            (_, _), (w, h_len), ang = cv2.minAreaRect(cl.astype(np.float32))
            length_m = min(5.4, max(3.4, max(float(w), float(h_len))))
            width_m = min(2.3, max(1.6, min(float(w), float(h_len))))
            yaw = math.radians(float(ang))
        else:
            length_m, width_m, yaw = 4.2, 1.85, 0.0
        cx, cy = float(cl[:, 0].mean()), float(cl[:, 1].mean())
        cars.append(
            {
                "cx": round(cx, 3),
                "cy": round(cy, 3),
                "length_m": round(length_m, 2),
                "width_m": round(width_m, 2),
                "yaw_rad": round(yaw, 4),
            }
        )

    trees: list[dict[str, Any]] = []
    if tree_pts:
        t_arr = np.asarray([[x, y] for x, y, _ in tree_pts], dtype=np.float64)
        t_rs = np.asarray([r for _, _, r in tree_pts], dtype=np.float64)
        for cl in _cluster_2d_points(t_arr, 1.8):
            cx, cy = float(cl[:, 0].mean()), float(cl[:, 1].mean())
            dists = np.linalg.norm(t_arr - np.array([cx, cy])[None, :], axis=1)
            r_med = float(np.median(t_rs[dists <= 1.8]))
            trees.append({"x": round(cx, 3), "y": round(cy, 3), "r": round(r_med, 3), "source": "owlv2"})

    poles: list[dict[str, Any]] = []
    if pole_pts:
        p_arr = np.asarray([[x, y] for x, y, _ in pole_pts], dtype=np.float64)
        p_rs = np.asarray([r for _, _, r in pole_pts], dtype=np.float64)
        for cl in _cluster_2d_points(p_arr, 1.0):
            cx, cy = float(cl[:, 0].mean()), float(cl[:, 1].mean())
            dists = np.linalg.norm(p_arr - np.array([cx, cy])[None, :], axis=1)
            r_med = float(np.median(p_rs[dists <= 1.0]))
            poles.append({"x": round(cx, 3), "y": round(cy, 3), "r": round(r_med, 3), "source": "owlv2"})

    return {
        "cleaned_slice": cleaned,
        "suppressed_cells": suppressed_cells,
        "cars": cars,
        "trees": trees,
        "poles": poles,
        "door_hints": door_hints,
    }


def _raymarch_grid(
    cam_pos: np.ndarray,
    ray_dir: np.ndarray,
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    *,
    max_dist_m: float = 12.0,
) -> np.ndarray | None:
    d = ray_dir / max(float(np.linalg.norm(ray_dir)), 1e-8)
    dims = np.array(grid.shape, dtype=np.int64)
    step = max(0.10, voxel_m * 0.75)
    t = 0.4
    while t <= max_dist_m:
        p = cam_pos + d * t
        idx = np.floor((p - origin) / voxel_m).astype(np.int64)
        if ((idx >= 0) & (idx < dims)).all():
            if grid[idx[0], idx[1], idx[2]]:
                return p
        t += step
    return None


def run_owlv2_tactical_semantics(
    run_dir: Path,
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    *,
    model_id: str = "google/owlv2-base-patch16-ensemble",
    max_frames: int = 24,
    device: str = "cuda:0",
    min_score: float = 0.25,
) -> tuple[list[SemanticHit3D], dict[str, Any]]:
    """Optionally run local OWLv2 over keyframes and ray-cast detections onto the tactical map."""
    fi_path = run_dir / "frames_index.json"
    path_path = run_dir / "path.json"
    if not fi_path.is_file() or not path_path.is_file():
        return [], {"semantic_ai": "none", "reason": "missing_frames_index_or_path"}

    try:
        fi = json.loads(fi_path.read_text(encoding="utf-8"))
        pd = json.loads(path_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return [], {"semantic_ai": "none", "reason": f"metadata_error: {exc}"}

    p_frames = pd.get("frames", [])
    i_frames = fi.get("frames", []) if isinstance(fi, dict) else fi
    usable: list[tuple[Path, np.ndarray, np.ndarray]] = []
    for i, entry in enumerate(i_frames):
        if not isinstance(entry, dict):
            continue
        rel = entry.get("rel_equirect") or entry.get("rel_front") or entry.get("image") or entry.get("path")
        if not rel:
            continue
        img_p = Path(rel) if Path(rel).is_absolute() else (run_dir / str(rel))
        if not img_p.is_file():
            continue
        p_idx = min(i, max(len(p_frames) - 1, 0))
        pos = np.asarray(entry["pos"], dtype=np.float64) if isinstance(entry.get("pos"), list) else (
            np.asarray(p_frames[p_idx]["pos"], dtype=np.float64) if p_frames else np.zeros(3)
        )
        if isinstance(entry.get("quat_wxyz"), list) and len(entry["quat_wxyz"]) == 4:
            fwd = _quat_wxyz_to_rot(entry["quat_wxyz"])[:, 0]
        elif p_frames:
            nxt = p_frames[min(p_idx + 1, len(p_frames) - 1)]["pos"]
            prv = p_frames[max(p_idx - 1, 0)]["pos"]
            fwd = np.asarray(nxt, dtype=np.float64) - np.asarray(prv, dtype=np.float64)
        else:
            fwd = np.array([1.0, 0.0, 0.0])
        if np.linalg.norm(fwd) < 1e-4:
            fwd = np.array([1.0, 0.0, 0.0])
        usable.append((img_p, pos, _look_rotation_from_forward(fwd)))

    if not usable:
        return [], {"semantic_ai": "none", "reason": "no_readable_keyframes"}
    if len(usable) > max_frames:
        pick = np.linspace(0, len(usable) - 1, num=max_frames, dtype=int)
        usable = [usable[j] for j in pick]

    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except Exception as exc:
        return [], {"semantic_ai": "none", "reason": f"import_error: {exc}"}

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    model = None
    processor = None
    hits: list[SemanticHit3D] = []
    peak_vram_mb = 0.0

    try:
        if use_cuda:
            torch.cuda.init()
            torch.cuda.set_device(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, torch_dtype=dtype).to(dev)
        model.eval()

        with torch.no_grad():
            for img_p, cam_pos, r_w2c in usable:
                image = Image.open(img_p).convert("RGB")
                w, h = image.size
                fx = fy = float(max(w, h)) * 0.5
                inputs = processor(text=[ALL_TACTICAL_LABELS], images=image, return_tensors="pt")
                inputs = {
                    k: (v.to(dev, dtype=dtype) if v.is_floating_point() else v.to(dev))
                    for k, v in inputs.items()
                }
                outputs = model(**inputs)
                target_sizes = torch.tensor([[h, w]], device=dev)
                res = processor.post_process_object_detection(outputs=outputs, target_sizes=target_sizes, threshold=min_score)[0]
                for sc, li, box in zip(res["scores"].cpu().tolist(), res["labels"].cpu().tolist(), res["boxes"].cpu().tolist()):
                    idx_l = int(li)
                    if not (0 <= idx_l < len(ALL_TACTICAL_LABELS)):
                        continue
                    x1, y1, x2, y2 = (float(v) for v in box)
                    u = 0.5 * (x1 + x2)
                    v = 0.5 * (y1 + y2)
                    ray_cam = np.array([(u - w * 0.5) / fx, (v - h * 0.5) / fy, 1.0], dtype=np.float64)
                    ray_w = r_w2c.T @ ray_cam
                    hit_pt = _raymarch_grid(cam_pos, ray_w, grid, origin, voxel_m)
                    if hit_pt is None:
                        continue
                    dist = float(np.linalg.norm(hit_pt - cam_pos))
                    est_r = max(0.18, min(2.2, 0.5 * ((x2 - x1) / fx) * dist))
                    hits.append(
                        SemanticHit3D(
                            label=ALL_TACTICAL_LABELS[idx_l],
                            score=float(sc),
                            pos_enu=(float(hit_pt[0]), float(hit_pt[1]), float(hit_pt[2])),
                            est_radius_m=est_r,
                        )
                    )
        if use_cuda:
            peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / 1e6, 1)
    except Exception as exc:
        return [], {"semantic_ai": "none", "reason": f"model_error: {exc}"}
    finally:
        del model
        del processor
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    return hits, {
        "semantic_ai": "owlv2",
        "frames_evaluated": len(usable),
        "semantic_hits": len(hits),
        "peak_vram_mb": peak_vram_mb,
    }


def build_floor_tactical_layer(
    index: int,
    floor_z: float,
    ceil_z: float,
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    path_xyz: np.ndarray | None = None,
    *,
    esdf: np.ndarray | None = None,
    semantic_hits: list[SemanticHit3D] | None = None,
) -> dict[str, Any]:
    """Build one clean vectorized tactical floor layer from ``grid`` / optional ``esdf``."""
    nx, ny, nz = (int(d) for d in grid.shape)
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    origin_xy = np.array([ox, oy], dtype=np.float64)

    # Head-height slice cuts OVER desks/chairs and UNDER ceilings/doorframes
    slice_z_min = floor_z + 1.35
    slice_z_max = min(ceil_z - 0.15, floor_z + 1.95)
    k0 = max(0, int(math.floor((slice_z_min - oz) / voxel_m)))
    k1 = min(nz, int(math.ceil((slice_z_max - oz) / voxel_m)))
    wall_slice = grid[:, :, k0:k1].any(axis=2) if k1 > k0 else np.zeros((nx, ny), dtype=bool)

    # Fallback wider band if scene slice is overly sparse (e.g., partial outdoor walls)
    if int(wall_slice.sum()) < 25:
        slice_z_min = floor_z + 0.80
        slice_z_max = min(ceil_z - 0.10, floor_z + 2.40)
        k0 = max(0, int(math.floor((slice_z_min - oz) / voxel_m)))
        k1 = min(nz, int(math.ceil((slice_z_max - oz) / voxel_m)))
        wall_slice = grid[:, :, k0:k1].any(axis=2) if k1 > k0 else np.zeros((nx, ny), dtype=bool)

    # Strip tiny isolated noise specks (< 6 cells) so corridors stay super clean
    wall_u8 = wall_slice.astype(np.uint8)
    lbl, n_c = ndimage.label(wall_u8, structure=np.ones((3, 3), dtype=np.uint8))
    if n_c > 0:
        sizes = np.bincount(lbl.ravel())
        keep_lbl = sizes >= 6
        keep_lbl[0] = False
        wall_slice = keep_lbl[lbl]

    # Seen / playable area mask derived strictly from flown path reach (prevents smeared grid-border boxes!)
    seen_mask = np.zeros((nx, ny), dtype=bool)
    if path_xyz is not None and len(path_xyz) > 0:
        fp = path_xyz[(path_xyz[:, 2] >= floor_z - 0.5) & (path_xyz[:, 2] <= ceil_z + 0.6)]
        if len(fp) == 0:
            fp = path_xyz
        r_cells = max(6, int(math.ceil(5.5 / max(voxel_m, 0.05))))
        step = max(1, len(fp) // 90)
        for p in fp[::step]:
            ci = int(math.floor((float(p[0]) - ox) / voxel_m))
            cj = int(math.floor((float(p[1]) - oy) / voxel_m))
            y0, y1 = max(0, ci - r_cells), min(nx, ci + r_cells + 1)
            x0, x1 = max(0, cj - r_cells), min(ny, cj + r_cells + 1)
            if y1 > y0 and x1 > x0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                seen_mask[y0:y1, x0:x1] |= ((yy - ci) ** 2 + (xx - cj) ** 2) <= (r_cells * r_cells)
    else:
        seen_mask |= wall_slice

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    seen_u8 = cv2.morphologyEx(seen_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    seen_mask = ndimage.binary_fill_holes(seen_u8.astype(bool))
    # Clip walls strictly to the natural playable silhouette (eliminates outer border box artifacts)
    wall_slice &= seen_mask

    # Indoor vs Outdoor mask: overhead ceiling voxels above head height inside seen area
    ck0 = max(0, int(math.floor((floor_z + 2.05 - oz) / voxel_m)))
    ck1 = min(nz, int(math.ceil((min(ceil_z + 1.5, floor_z + 5.0) - oz) / voxel_m)))
    if ck1 > ck0:
        overhead_count = grid[:, :, ck0:ck1].sum(axis=2)
        indoor_raw = (overhead_count >= 1) & seen_mask
    else:
        indoor_raw = np.zeros((nx, ny), dtype=bool)
    k_ind_close = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    k_ind_open = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    ind_u8 = cv2.morphologyEx(indoor_raw.astype(np.uint8), cv2.MORPH_CLOSE, k_ind_close)
    ind_u8 = cv2.morphologyEx(ind_u8, cv2.MORPH_OPEN, k_ind_open)
    indoor_mask = ndimage.binary_fill_holes(ind_u8.astype(bool)) & seen_mask

    # Optional semantic clutter suppression + cars / trees / poles
    suppressed_cells = 0
    cars: list[dict[str, float]] = []
    trees: list[dict[str, Any]] = []
    sem_poles: list[dict[str, Any]] = []
    door_hints: list[tuple[float, float]] = []
    if semantic_hits:
        sem_out = project_semantic_hits_to_map(semantic_hits, floor_z, ceil_z, wall_slice, origin_xy, voxel_m)
        wall_slice = sem_out["cleaned_slice"]
        suppressed_cells = int(sem_out["suppressed_cells"])
        cars = sem_out["cars"]
        trees = sem_out["trees"]
        sem_poles = sem_out["poles"]
        door_hints = sem_out["door_hints"]

    # Geometric tall circular columns/poles extracted as crisp circles (removed from wall_polys)
    geom_poles, wall_no_poles = _extract_circular_poles(wall_slice, grid, origin, voxel_m, floor_z)

    # Merge semantic poles into geometric poles without duplicating nearby circles
    poles = list(geom_poles)
    for sp in sem_poles:
        if not any(math.hypot(sp["x"] - gp["x"], sp["y"] - gp["y"]) < 0.85 for gp in poles):
            poles.append(sp)

    # Vectorize crisp wall polygons & snapped wall segments
    eps_m = max(0.18, voxel_m * 1.05)
    seen_polys = _contours_to_world_polys(seen_mask.astype(np.uint8), origin_xy, voxel_m, eps_m=eps_m * 1.5, min_area_cells=12.0)
    indoor_polys = _contours_to_world_polys(indoor_mask.astype(np.uint8), origin_xy, voxel_m, eps_m=eps_m * 1.2, min_area_cells=24.0)
    wall_polys, wall_segments = _snap_dominant_angle_segments(
        # Tiny noise blobs are already removed by `sizes >= 6`; keep min_area_cells low so 1-voxel-thick walls survive cv2.contourArea!
        _contours_to_world_polys(wall_no_poles.astype(np.uint8), origin_xy, voxel_m, eps_m=eps_m, min_area_cells=1.5)
    )

    esdf_mid = esdf[:, :, k0:k1].max(axis=2) if (esdf is not None and esdf.shape == grid.shape and k1 > k0) else None
    doors = _detect_doors_from_segments(wall_segments, wall_no_poles, seen_mask, origin_xy, voxel_m, esdf_slice=esdf_mid)
    # Mark door hints that confirmed a gap near an existing door
    for d in doors:
        if any(math.hypot(d["x"] - hx, d["y"] - hy) < 1.2 for hx, hy in door_hints):
            d["source"] = "owlv2"  # type: ignore[assignment]

    return {
        "index": int(index),
        "label": f"F{index + 1}",
        "floor_z": round(float(floor_z), 3),
        "ceil_z": round(float(ceil_z), 3),
        "slice_z_min": round(float(slice_z_min), 3),
        "slice_z_max": round(float(slice_z_max), 3),
        "seen_polys": seen_polys,
        "indoor_polys": indoor_polys,
        "wall_polys": wall_polys,
        "wall_segments": wall_segments,
        "doors": doors,
        "poles": poles,
        "trees": trees,
        "cars": cars,
        "stats": {
            "wall_polys": len(wall_polys),
            "wall_segments": len(wall_segments),
            "indoor_polys": len(indoor_polys),
            "doors": len(doors),
            "poles": len(poles),
            "trees": len(trees),
            "cars": len(cars),
            "suppressed_clutter_cells": suppressed_cells,
        },
    }


def build_tactical_map(
    run_dir: Path | str,
    *,
    semantic_ai: bool = False,
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Generate ``tactical_map.json`` payload from an existing run directory (zero 3DGS re-train)."""
    run = Path(run_dir).resolve()
    c_meta_path = run / "collision_meta.json"
    c_bin_path = run / "collision_grid.bin"
    if not c_meta_path.is_file() or not c_bin_path.is_file():
        raise FileNotFoundError(f"Missing collision_meta.json or collision_grid.bin in {run}")

    c_meta = json.loads(c_meta_path.read_text(encoding="utf-8"))
    grid = decode_collision_grid(c_bin_path.read_bytes(), c_meta)
    origin = np.asarray(c_meta["origin"], dtype=np.float64)
    voxel_m = float(c_meta["voxel_m"])

    path_xyz: np.ndarray | None = None
    path_json = run / "path.json"
    if path_json.is_file():
        pd = json.loads(path_json.read_text(encoding="utf-8"))
        frames = pd.get("frames", [])
        if frames:
            path_xyz = np.asarray([f["pos"] for f in frames], dtype=np.float64)

    esdf: np.ndarray | None = None
    e_meta_path = run / ESDF_META_FILE
    e_bin_path = run / ESDF_GRID_FILE
    if e_meta_path.is_file() and e_bin_path.is_file():
        try:
            e_meta = json.loads(e_meta_path.read_text(encoding="utf-8"))
            esdf = decode_esdf_grid(e_bin_path.read_bytes(), e_meta)
        except Exception:
            esdf = None

    sem_hits: list[SemanticHit3D] = []
    sem_info: dict[str, Any] = {"semantic_ai": "none"}
    if semantic_ai:
        dev = "cpu" if cpu_only else "cuda:0"
        sem_hits, sem_info = run_owlv2_tactical_semantics(run, grid, origin, voxel_m, device=dev)

    intervals = detect_floors(grid, origin, voxel_m, path_xyz)
    floors = [
        build_floor_tactical_layer(
            i,
            fz,
            cz,
            grid,
            origin,
            voxel_m,
            path_xyz,
            esdf=esdf,
            semantic_hits=sem_hits,
        )
        for i, (fz, cz) in enumerate(intervals)
    ]

    dims = grid.shape
    return {
        "schema_version": "1.0",
        "coordinate_frame": "ENU_right_handed_meters",
        "palette": PALETTE_ID,
        "semantic_ai": sem_info.get("semantic_ai", "none"),
        "semantic_info": sem_info,
        "bounds": {
            "min_x": round(float(origin[0]), 3),
            "max_x": round(float(origin[0] + dims[0] * voxel_m), 3),
            "min_y": round(float(origin[1]), 3),
            "max_y": round(float(origin[1] + dims[1] * voxel_m), 3),
        },
        "floors": floors,
    }


def render_tactical_preview_png(
    tactical_map: dict[str, Any],
    floor_idx: int,
    out_path: Path | str,
    *,
    size_px: int = 800,
) -> Path:
    """Render a high-contrast teal/charcoal/white preview PNG for automated & human visual audits."""
    floors = tactical_map.get("floors", [])
    floor = floors[max(0, min(floor_idx, len(floors) - 1))]
    b = tactical_map["bounds"]
    span_x = max(b["max_x"] - b["min_x"], 1.0)
    span_y = max(b["max_y"] - b["min_y"], 1.0)
    pad = 24
    scale = (size_px - 2 * pad) / max(span_x, span_y)
    ox = (size_px - span_x * scale) * 0.5 - b["min_x"] * scale
    oy = (size_px + span_y * scale) * 0.5 + b["min_y"] * scale

    def _to_px(xy: list[float] | tuple[float, float]) -> tuple[int, int]:
        return (int(round(ox + xy[0] * scale)), int(round(oy - xy[1] * scale)))

    canvas = np.full((size_px, size_px, 3), _PALETTE_BGR["exterior"], dtype=np.uint8)

    # 1. Playable outdoor ground
    for poly in floor.get("seen_polys", []):
        pts = np.array([_to_px(p) for p in poly], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], _PALETTE_BGR["outdoor"])
        cv2.polylines(canvas, [pts], True, _PALETTE_BGR["outline"], 1, cv2.LINE_AA)

    # 2. Indoor teal rooms
    for poly in floor.get("indoor_polys", []):
        pts = np.array([_to_px(p) for p in poly], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], _PALETTE_BGR["indoor"])
        cv2.polylines(canvas, [pts], True, _PALETTE_BGR["outline"], 1, cv2.LINE_AA)

    # 3. Solid walls + crisp white outlines
    for poly in floor.get("wall_polys", []):
        pts = np.array([_to_px(p) for p in poly], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], _PALETTE_BGR["wall_fill"])
        cv2.polylines(canvas, [pts], True, _PALETTE_BGR["outline"], 2, cv2.LINE_AA)

    # 4. Doorways
    for d in floor.get("doors", []):
        ang = float(d["angle_rad"])
        hw = float(d["width_m"]) * 0.5
        p1 = _to_px((d["x"] - math.cos(ang) * hw, d["y"] - math.sin(ang) * hw))
        p2 = _to_px((d["x"] + math.cos(ang) * hw, d["y"] + math.sin(ang) * hw))
        cv2.line(canvas, p1, p2, _PALETTE_BGR["door"], 2, cv2.LINE_AA)

    # 5. Poles / columns (circles)
    for p in floor.get("poles", []):
        c = _to_px((p["x"], p["y"]))
        r_px = max(4, int(round(float(p["r"]) * scale)))
        cv2.circle(canvas, c, r_px, _PALETTE_BGR["pole_fill"], -1, cv2.LINE_AA)
        cv2.circle(canvas, c, r_px, _PALETTE_BGR["outline"], 2, cv2.LINE_AA)
        cv2.circle(canvas, c, max(1, r_px // 4), _PALETTE_BGR["outline"], -1, cv2.LINE_AA)

    # 6. Trees (circles)
    for t in floor.get("trees", []):
        c = _to_px((t["x"], t["y"]))
        r_px = max(6, int(round(float(t["r"]) * scale)))
        cv2.circle(canvas, c, r_px, _PALETTE_BGR["tree_fill"], -1, cv2.LINE_AA)
        cv2.circle(canvas, c, r_px, _PALETTE_BGR["outline"], 2, cv2.LINE_AA)

    # 7. Cars (oriented rectangles)
    for car in floor.get("cars", []):
        cx, cy = float(car["cx"]), float(car["cy"])
        hl, hw = float(car["length_m"]) * 0.5, float(car["width_m"]) * 0.5
        ca, sa = math.cos(float(car["yaw_rad"])), math.sin(float(car["yaw_rad"]))
        corners = [
            _to_px((cx + lx * ca - ly * sa, cy + lx * sa + ly * ca))
            for lx, ly in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))
        ]
        pts = np.array(corners, dtype=np.int32)
        cv2.fillPoly(canvas, [pts], _PALETTE_BGR["car_fill"])
        cv2.polylines(canvas, [pts], True, _PALETTE_BGR["outline"], 2, cv2.LINE_AA)

    label = f"{floor['label']}  z={floor['floor_z']:.1f}m..{floor['ceil_z']:.1f}m  walls={floor['stats']['wall_polys']} doors={floor['stats']['doors']} poles={floor['stats']['poles']} trees={floor['stats']['trees']} cars={floor['stats']['cars']}"
    cv2.putText(canvas, label, (14, size_px - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _PALETTE_BGR["outline"], 1, cv2.LINE_AA)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, png = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Failed to encode tactical map preview PNG.")
    out.write_bytes(png.tobytes())
    return out
