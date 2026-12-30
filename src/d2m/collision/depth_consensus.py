"""Noise-free multi-view depth-spread & grazing-angle consensus collision grid builder (M4.6).

Adapts the proven depth-spread recipe from ``d2m.gs.floor_plan._seen_surfaces`` cleanly inside
``d2m.collision`` (zero edits to ``src/d2m/gs/``):
  1. Render 6-face cubemaps along subsampled ``path.json`` stops via ``gsplat.rasterization``.
  2. Compute expected depth ``E[z]``, depth spread ``sqrt(E[z^2] - E[z]^2)``, and local surface
     normal via central depth gradients.
  3. **Give up / discard** any pixel with low alpha (``< min_alpha``), high depth spread
     (``> max_spread_m``), grazing viewing angle (``|dot(n, v)| < cos(max_incidence_deg)``),
     or distance beyond ``reach_m``.
  4. Carve free space along confirmed rays to erase mid-air floaters.
  5. Require multi-view consensus (``>= min_views`` distinct camera stops per voxel), strip
     isolated stray spikes, prune small disconnected clusters, close floor/ceiling holes,
     and carve the guaranteed-free flight tube around ``path.json``.

Also provides ``build_cpu_sor_collision_grid``: a pure-CPU cross-OS fallback (``cKDTree``
Statistical Outlier Removal + ray carving) when CUDA or ``gsplat`` is unavailable (e.g., macOS
or Spirula-only runs).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from d2m.collision.voxel_grid import (
    close_floor_and_ceiling,
    drop_small_groups,
    load_ply_collision_points,
    ray_hits,
    solid_voxels,
    tube_mask,
)

# 6 cubemap faces: rows are camera x (right), y (down), z (forward) axes in ENU world coordinates.
_CUBE_FACES: list[list[list[float]]] = [
    [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]],   # +X (East)
    [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]],   # -X (West)
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],    # +Y (North)
    [[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],  # -Y (South)
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],   # -Z (Down)
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],     # +Z (Up)
]


@dataclass(frozen=True)
class ConsensusConfig:
    """Configuration for multi-view depth-spread & grazing-angle consensus occupancy."""

    voxel_m: float = 0.20
    stop_spacing_m: float = 0.50
    face_px: int = 256
    reach_m: float = 8.0
    min_alpha: float = 0.85
    max_spread_m: float = 0.08
    open_spread_m: float = 0.35
    max_incidence_deg: float = 68.0
    min_views: int = 3
    min_group: int = 40
    tube_radius_m: float = 0.55
    margin_m: float = 10.0
    max_cells: float = 6e7
    max_free_rays_per_stop: int = 4096
    # CPU SOR fallback parameters
    sor_k: int = 16
    sor_std_ratio: float = 1.5
    cpu_min_opacity: float = 0.65
    cpu_max_scale_m: float = 0.60


def subsample_path_stops(path_xyz: np.ndarray, spacing_m: float) -> np.ndarray:
    """Select camera stops spaced roughly ``spacing_m`` apart along ``path_xyz``."""
    pts = np.asarray(path_xyz, dtype=np.float64)
    if len(pts) <= 1 or spacing_m <= 0.0:
        return pts
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-4:
        return pts[:1]
    targets = np.arange(0.0, total + spacing_m * 0.5, spacing_m)
    idx = np.unique(np.clip(np.searchsorted(cum, targets), 0, len(pts) - 1))
    return pts[idx]


def compute_depth_normals_and_cos_incidence(local_xyz: Any) -> Any:
    """Compute ``|dot(normal, view_dir)|`` per pixel from camera-space ``[H, W, 3]`` coordinates.

    Works with ``torch.Tensor``. Border pixels are padded with ``0.0`` (rejected by incidence gate).
    """
    import torch

    h, w, _ = local_xyz.shape
    cos_inc = torch.zeros((h, w), dtype=local_xyz.dtype, device=local_xyz.device)
    if h < 3 or w < 3:
        return cos_inc

    du = local_xyz[1:-1, 2:, :] - local_xyz[1:-1, :-2, :]
    dv = local_xyz[2:, 1:-1, :] - local_xyz[:-2, 1:-1, :]
    normal = torch.linalg.cross(du, dv, dim=-1)
    n_norm = torch.linalg.norm(normal, dim=-1, keepdim=True)
    normal = normal / n_norm.clamp_min(1e-8)

    center = local_xyz[1:-1, 1:-1, :]
    c_norm = torch.linalg.norm(center, dim=-1, keepdim=True)
    view_dir = -center / c_norm.clamp_min(1e-8)

    valid = (n_norm[..., 0] > 1e-7) & (c_norm[..., 0] > 1e-6) & torch.isfinite(center).all(dim=-1)
    dot = torch.abs((normal * view_dir).sum(dim=-1)).clamp(0.0, 1.0)
    cos_inc[1:-1, 1:-1] = torch.where(valid, dot, torch.zeros_like(dot))
    return cos_inc


def _strip_stray_spikes(grid: np.ndarray, *, min_26_neighbors: int = 3) -> np.ndarray:
    """Remove isolated 1-voxel spikes while preserving clean 1-voxel-thick flat walls/floors."""
    if not grid.any():
        return grid.copy()
    kernel = np.ones((3, 3, 3), dtype=np.uint8)
    kernel[1, 1, 1] = 0
    nb_count = ndimage.convolve(grid.astype(np.uint8), kernel, mode="constant", cval=0)
    return grid & (nb_count >= int(min_26_neighbors))


def _resolve_grid_bounds(
    path_arr: np.ndarray,
    voxel_m: float,
    margin_m: float,
    max_cells: float,
) -> tuple[float, np.ndarray, tuple[int, int, int]]:
    eff_voxel = float(voxel_m)
    lo_m = path_arr.min(axis=0) - margin_m
    hi_m = path_arr.max(axis=0) + margin_m
    while float(np.prod(np.maximum((hi_m - lo_m) / eff_voxel, 1.0))) > max_cells:
        eff_voxel = round(eff_voxel * 1.25, 3)
    lo_k = np.floor(lo_m / eff_voxel).astype(np.int64) - 1
    hi_k = np.ceil(hi_m / eff_voxel).astype(np.int64) + 2
    dims = tuple(int(max(1, d)) for d in (hi_k - lo_k))
    origin = lo_k.astype(np.float64) * eff_voxel
    return eff_voxel, origin, dims


def fuse_multiview_votes(
    hit_counts: np.ndarray,
    free_counts: np.ndarray,
    *,
    min_views: int = 3,
    free_ratio: float = 2.0,
) -> np.ndarray:
    """Keep voxels seen by at least ``min_views`` distinct stops and not strongly carved free."""
    return (hit_counts >= int(min_views)) & (free_counts.astype(np.float64) < hit_counts.astype(np.float64) * float(free_ratio))


def _carve_rays_into_free_counts(
    free_counts: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    stop_pos: np.ndarray,
    endpoints: np.ndarray,
    *,
    max_rays: int = 4096,
    end_fraction: float = 0.90,
) -> None:
    """Increment ``free_counts`` (max +1 per voxel per stop) along rays from ``stop_pos`` to ``endpoints``."""
    if len(endpoints) == 0:
        return
    if len(endpoints) > max_rays:
        stride = max(1, len(endpoints) // max_rays)
        pts = endpoints[::stride][:max_rays]
    else:
        pts = endpoints

    dims = np.array(free_counts.shape, dtype=np.int64)
    ny, nz = dims[1], dims[2]
    dists = np.linalg.norm(pts - stop_pos[None, :], axis=1)
    max_d = float(dists.max()) if len(dists) else 0.0
    if max_d < voxel_m:
        return
    n_steps = max(2, int(math.ceil((max_d * end_fraction) / (voxel_m * 0.75))))
    t = np.linspace(0.05, end_fraction, n_steps, dtype=np.float64)

    # Chunk rays to keep peak RAM modest
    seen_chunks: list[np.ndarray] = []
    for start in range(0, len(pts), 512):
        sub = pts[start : start + 512]
        samples = stop_pos[None, None, :] + (sub - stop_pos[None, :])[:, None, :] * t[None, :, None]
        idx = np.floor((samples.reshape(-1, 3) - origin) / voxel_m).astype(np.int64)
        valid = ((idx >= 0) & (idx < dims)).all(axis=1)
        if not valid.any():
            continue
        iv = idx[valid]
        flat = iv[:, 0] * (ny * nz) + iv[:, 1] * nz + iv[:, 2]
        seen_chunks.append(np.unique(flat))

    if not seen_chunks:
        return
    unique_flat = np.unique(np.concatenate(seen_chunks))
    free_counts.ravel()[unique_flat] = np.minimum(
        free_counts.ravel()[unique_flat].astype(np.int32) + 1, 65535
    ).astype(np.uint16)


def _compute_common_stats(
    grid: np.ndarray,
    origin: np.ndarray,
    eff_voxel: float,
    path_arr: np.ndarray,
    up: np.ndarray,
    blocked_before: np.ndarray,
    closed_info: dict[str, int],
    extra: dict[str, Any],
) -> dict[str, Any]:
    hits = ray_hits(grid, origin, eff_voxel, path_arr, up=up)
    horiz_hits = hits[:, :16] if len(hits) else np.zeros((0, 16))
    return {
        "voxel_m": float(eff_voxel),
        "dims": [int(d) for d in grid.shape],
        "solid_voxels": int(grid.sum()),
        **closed_info,
        "path_blocked_pct": round(float(blocked_before.mean() * 100.0), 2),
        "ray_hit_pct": round(float((~np.isnan(horiz_hits)).mean() * 100.0), 2) if horiz_hits.size else 0.0,
        "ray_hit_median_m": (
            round(float(np.nanmedian(horiz_hits)), 2)
            if horiz_hits.size and (~np.isnan(horiz_hits)).any()
            else None
        ),
        "ceiling_hit_pct": round(float((~np.isnan(hits[:, 16])).mean() * 100.0), 2) if len(hits) else 0.0,
        "floor_hit_pct": round(float((~np.isnan(hits[:, 17])).mean() * 100.0), 2) if len(hits) else 0.0,
        **extra,
    }


def _finalize_grid(
    grid: np.ndarray,
    origin: np.ndarray,
    eff_voxel: float,
    path_arr: np.ndarray,
    up: np.ndarray,
    config: ConsensusConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    grid = _strip_stray_spikes(grid, min_26_neighbors=3)
    grid = drop_small_groups(grid, config.min_group)
    grid, closed_info = close_floor_and_ceiling(grid, origin, eff_voxel, path_arr, up=up)

    tube = tube_mask(grid.shape, origin, eff_voxel, path_arr, config.tube_radius_m)
    dims = np.array(grid.shape, dtype=np.int64)
    pts = np.clip(np.floor((path_arr - origin) / eff_voxel).astype(np.int64), 0, dims - 1)
    blocked_before = grid[pts[:, 0], pts[:, 1], pts[:, 2]].copy()
    grid &= ~tube
    return grid, blocked_before, closed_info


def build_cpu_sor_collision_grid(
    xyz: np.ndarray,
    opacity: np.ndarray,
    scale_max: np.ndarray,
    path_xyz: np.ndarray,
    *,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
    config: ConsensusConfig = ConsensusConfig(),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pure-CPU cross-OS fallback: strict opacity/scale gate + Statistical Outlier Removal + ray carving."""
    path_arr = np.asarray(path_xyz, dtype=np.float64)
    if path_arr.ndim != 2 or path_arr.shape[1] != 3 or len(path_arr) == 0:
        raise ValueError("path_xyz must be a non-empty (N, 3) array.")

    eff_voxel, _, _ = _resolve_grid_bounds(path_arr, config.voxel_m, config.margin_m, config.max_cells)
    region = (path_arr.min(axis=0) - config.margin_m, path_arr.max(axis=0) + config.margin_m)

    keep = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(opacity)
        & np.isfinite(scale_max)
        & (opacity > float(config.cpu_min_opacity))
        & (scale_max < float(config.cpu_max_scale_m))
        & ((xyz >= region[0]) & (xyz <= region[1])).all(axis=1)
    )
    total_candidates = int(len(xyz))
    pts = np.asarray(xyz[keep], dtype=np.float64)

    if len(pts) >= 4:
        k = min(int(config.sor_k), len(pts) - 1)
        tree = cKDTree(pts)
        dists, _ = tree.query(pts, k=k + 1)
        mean_d = dists[:, 1:].mean(axis=1)
        mu = float(mean_d.mean())
        sigma = float(mean_d.std())
        sor_keep = mean_d <= (mu + float(config.sor_std_ratio) * sigma)
        pts = pts[sor_keep]
        opa_f = np.ones(len(pts), dtype=np.float32)
        sca_f = np.full(len(pts), 0.1, dtype=np.float32)
    else:
        opa_f = np.ones(len(pts), dtype=np.float32)
        sca_f = np.full(len(pts), 0.1, dtype=np.float32)

    discarded_pct = (
        round((1.0 - len(pts) / max(total_candidates, 1)) * 100.0, 2) if total_candidates > 0 else 0.0
    )

    grid, origin = solid_voxels(
        pts.astype(np.float32),
        opa_f,
        sca_f,
        eff_voxel,
        min_opacity=0.0,
        max_scale_m=10.0,
        region=region,
    )

    # Light ray carving from camera stops toward nearby solid points to suppress isolated mid-air remnants
    stops = subsample_path_stops(path_arr, max(config.stop_spacing_m, 1.0))
    if len(pts) > 0 and grid.any():
        solid_idx = np.argwhere(grid)
        solid_pts = (solid_idx.astype(np.float64) + 0.5) * eff_voxel + origin
        # Remove isolated voxels whose 26-neighborhood is too sparse before finalizing
        free_counts = np.zeros(grid.shape, dtype=np.uint16)
        hit_counts = grid.astype(np.uint16) * np.uint16(config.min_views)
        if len(solid_pts) > 0:
            s_tree = cKDTree(solid_pts)
            for stop in stops:
                nb_idx = s_tree.query_ball_point(stop, r=min(config.reach_m, 6.0))
                if not nb_idx:
                    continue
                _carve_rays_into_free_counts(
                    free_counts,
                    origin,
                    eff_voxel,
                    stop,
                    solid_pts[np.asarray(nb_idx, dtype=np.int64)],
                    max_rays=256,
                    end_fraction=0.75,
                )
        # Only carve away voxels crossed repeatedly from multiple stops AND sparse
        kernel = np.ones((3, 3, 3), dtype=np.uint8)
        kernel[1, 1, 1] = 0
        dense = ndimage.convolve(grid.astype(np.uint8), kernel, mode="constant", cval=0) >= 6
        grid = grid & (dense | (free_counts < config.min_views))
        del hit_counts

    grid, blocked_before, closed_info = _finalize_grid(grid, origin, eff_voxel, path_arr, up, config)
    stats = _compute_common_stats(
        grid,
        origin,
        eff_voxel,
        path_arr,
        up,
        blocked_before,
        closed_info,
        {
            "mode": "consensus_cpu_sor",
            "stops_rendered": int(len(stops)),
            "discarded_noise_pct": discarded_pct,
            "peak_vram_mb": 0.0,
        },
    )
    return grid, origin, stats


def build_consensus_collision_grid(
    ply_path: Path | str,
    path_xyz: np.ndarray,
    *,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
    config: ConsensusConfig = ConsensusConfig(),
    device: str = "cuda:0",
    cpu_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a noise-free collision grid via GPU multi-view depth-spread & grazing-angle consensus.

    Automatically falls back to ``build_cpu_sor_collision_grid`` when ``cpu_only=True``, CUDA is
    unavailable, or ``gsplat`` cannot be imported.
    """
    path_arr = np.asarray(path_xyz, dtype=np.float64)
    if path_arr.ndim != 2 or path_arr.shape[1] != 3 or len(path_arr) == 0:
        raise ValueError("path_xyz must be a non-empty (N, 3) array.")

    can_use_gpu = False
    if not cpu_only:
        try:
            import gsplat  # noqa: F401
            import torch

            can_use_gpu = bool(torch.cuda.is_available())
        except Exception:
            can_use_gpu = False

    if not can_use_gpu:
        xyz, opacity, scale_max = load_ply_collision_points(ply_path)
        return build_cpu_sor_collision_grid(xyz, opacity, scale_max, path_arr, up=up, config=config)

    import gsplat
    import torch

    from d2m.foveated.scene import GPUSceneBuffer

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    eff_voxel, origin, dims = _resolve_grid_bounds(path_arr, config.voxel_m, config.margin_m, config.max_cells)
    ny, nz = dims[1], dims[2]
    hit_counts = np.zeros(dims, dtype=np.uint16)
    free_counts = np.zeros(dims, dtype=np.uint16)
    stops = subsample_path_stops(path_arr, config.stop_spacing_m)
    cos_thresh = math.cos(math.radians(config.max_incidence_deg))

    total_pixels = 0
    accepted_solid_pixels = 0
    scene = None
    peak_vram_mb = 0.0

    try:
        scene = GPUSceneBuffer.from_ply(ply_path, device=dev)
        face_px = int(config.face_px)
        half = face_px / 2.0
        K = torch.tensor([[half, 0.0, half], [0.0, half, half], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
        lin = (torch.arange(face_px, dtype=torch.float32, device=dev) + 0.5 - half) / half
        vv, uu = torch.meshgrid(lin, lin, indexing="ij")
        rays = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1)
        faces = torch.tensor(_CUBE_FACES, dtype=torch.float32, device=dev)
        ones_col = torch.ones((scene.num_gaussians,), dtype=torch.float32, device=dev)

        dims_arr = np.array(dims, dtype=np.int64)

        with torch.no_grad():
            for stop_np in stops:
                pos = torch.tensor(stop_np, dtype=torch.float32, device=dev)
                viewmats = torch.eye(4, dtype=torch.float32, device=dev).repeat(len(faces), 1, 1)
                viewmats[:, :3, :3] = faces
                viewmats[:, :3, 3] = -(faces @ pos)

                stop_solid_chunks: list[np.ndarray] = []
                stop_open_chunks: list[np.ndarray] = []

                for i in range(len(faces)):
                    face = faces[i]
                    z = (scene.means - pos) @ face[2]
                    colors = torch.stack([z, z * z, ones_col], dim=-1)
                    drawn, alpha, _ = gsplat.rasterization(
                        means=scene.means,
                        quats=scene.quats,
                        scales=scene.scales,
                        opacities=scene.opacities,
                        colors=colors,
                        viewmats=viewmats[i : i + 1],
                        Ks=K[None],
                        width=face_px,
                        height=face_px,
                        sh_degree=None,
                        near_plane=0.1,
                        packed=True,
                    )
                    alpha_2d = alpha[0, :, :, 0]
                    depth, squared = (drawn[0, :, :, :2] / alpha[0].clamp_min(1e-3)).unbind(-1)
                    spread = (squared - depth * depth).clamp_min(0.0).sqrt()
                    local = rays * depth[..., None]
                    dist = torch.linalg.norm(local, dim=-1)
                    cos_inc = compute_depth_normals_and_cos_incidence(local)

                    in_range = (alpha_2d >= config.min_alpha) & (dist <= config.reach_m) & torch.isfinite(depth)
                    solid_ok = in_range & (spread <= config.max_spread_m) & (cos_inc >= cos_thresh)
                    open_ok = in_range & (spread <= config.open_spread_m)

                    total_pixels += int(face_px * face_px)
                    accepted_solid_pixels += int(solid_ok.sum().item())

                    if solid_ok.any():
                        pts_s = (local[solid_ok] @ face + pos).cpu().numpy()
                        stop_solid_chunks.append(pts_s)
                    if open_ok.any():
                        pts_o = (local[open_ok] @ face + pos).cpu().numpy()
                        stop_open_chunks.append(pts_o)

                # Multi-view hit vote: at most +1 per voxel per camera stop
                if stop_solid_chunks:
                    pts_all = np.concatenate(stop_solid_chunks, axis=0)
                    idx = np.floor((pts_all - origin) / eff_voxel).astype(np.int64)
                    valid = ((idx >= 0) & (idx < dims_arr)).all(axis=1)
                    if valid.any():
                        iv = idx[valid]
                        flat = np.unique(iv[:, 0] * (ny * nz) + iv[:, 1] * nz + iv[:, 2])
                        hit_counts.ravel()[flat] = np.minimum(
                            hit_counts.ravel()[flat].astype(np.int32) + 1, 65535
                        ).astype(np.uint16)

                # Free-space ray carving along confirmed rays
                if stop_open_chunks:
                    pts_open = np.concatenate(stop_open_chunks, axis=0)
                    _carve_rays_into_free_counts(
                        free_counts,
                        origin,
                        eff_voxel,
                        stop_np,
                        pts_open,
                        max_rays=config.max_free_rays_per_stop,
                        end_fraction=0.90,
                    )

        if dev.type == "cuda":
            peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / 1e6, 1)
    finally:
        if scene is not None:
            del scene
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    grid = fuse_multiview_votes(hit_counts, free_counts, min_views=config.min_views)
    discarded_pct = (
        round((1.0 - accepted_solid_pixels / max(total_pixels, 1)) * 100.0, 2) if total_pixels > 0 else 0.0
    )
    grid, blocked_before, closed_info = _finalize_grid(grid, origin, eff_voxel, path_arr, up, config)
    stats = _compute_common_stats(
        grid,
        origin,
        eff_voxel,
        path_arr,
        up,
        blocked_before,
        closed_info,
        {
            "mode": "consensus_gpu",
            "stops_rendered": int(len(stops)),
            "discarded_noise_pct": discarded_pct,
            "peak_vram_mb": peak_vram_mb,
        },
    )
    return grid, origin, stats
