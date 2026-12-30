"""Weighted TSDF fusion, ESDF computation & pure-NumPy Surface Nets mesh proxy (M4.7).

Implements the industry-standard Voxblox / Splat-Nav style physicality stack on top of existing
3DGS reconstructions (**zero re-training**):
  1. Multi-view depth-spread + grazing-angle rendering via ``gsplat`` (reusing the M4.6 noise
     discard policy — discards uncertain pixels instead of guessing geometry).
  2. Weighted Truncated Signed Distance Field (TSDF) fusion where every confirmed camera ray
     pushes hallway air strongly positive (free space), erasing mid-air floaters mathematically.
  3. Euclidean Signed Distance Field (ESDF) via ``scipy.ndimage.distance_transform_edt`` with
     ``int8`` + ``zlib`` quantization for O(1) trilinear distance & smooth gradient-normal sliding
     in the browser ``CollisionWorld``.
  4. Pure-NumPy vectorized Surface Nets zero-crossing mesh extractor + sparse-graph island
     pruning + ``D2MM`` binary codec for crisp occluded surface outlines (zero fake hallway OBBs).

Also provides ``build_tsdf_cpu_fallback`` (cross-OS, zero CUDA/gsplat required) and automatic
adaptive retry if a fuzzier engine (e.g. Spirula) produces sparse wall coverage on pass 1.
"""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from d2m.collision.depth_consensus import (
    _CUBE_FACES,
    _resolve_grid_bounds,
    compute_depth_normals_and_cos_incidence,
    subsample_path_stops,
)
from d2m.collision.voxel_grid import (
    close_floor_and_ceiling,
    load_ply_collision_points,
    ray_hits,
    solid_voxels,
    tube_mask,
)

TSDF_MESH_FILE = "tsdf_mesh.bin"
ESDF_GRID_FILE = "esdf_grid.bin"
ESDF_META_FILE = "esdf_meta.json"
_D2MM_MAGIC = b"D2MM"
_D2MM_VERSION = 1

# 8 corners of a 2x2x2 dual cell in (dx, dy, dz) order
_CUBE_CORNERS = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ],
    dtype=np.int64,
)

# 12 edges of a unit cube as pairs of corner indices from _CUBE_CORNERS
_CUBE_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),  # X edges
    (0, 2), (1, 3), (4, 6), (5, 7),  # Y edges
    (0, 4), (1, 5), (2, 6), (3, 7),  # Z edges
)


@dataclass(frozen=True)
class TsdfConfig:
    """Configuration for TSDF fusion, ESDF distance quantization, and Surface Nets extraction."""

    voxel_m: float = 0.20
    trunc_m: float = 0.60
    stop_spacing_m: float = 0.50
    face_px: int = 256
    reach_m: float = 8.0
    min_alpha: float = 0.80
    max_spread_m: float = 0.10
    open_spread_m: float = 0.38
    max_incidence_deg: float = 72.0
    min_weight: float = 2.0
    tube_radius_m: float = 0.45
    margin_m: float = 10.0
    max_cells: float = 3.5e7
    max_surface_pts_per_stop: int = 32768
    max_free_rays_per_stop: int = 6144
    esdf_min_m: float = -0.8
    esdf_max_m: float = 2.4
    min_island_tris: int = 40
    # CPU fallback SOR parameters
    sor_k: int = 16
    sor_std_ratio: float = 1.5
    cpu_min_opacity: float = 0.65
    cpu_max_scale_m: float = 0.60


def _accumulate_unique_weighted(
    tsdf_sum: np.ndarray,
    weights: np.ndarray,
    flat_idx: np.ndarray,
    values: np.ndarray,
    *,
    per_stop_weight: float = 1.0,
) -> None:
    """Update TSDF sum and weight at most ``per_stop_weight`` per voxel per camera stop."""
    if len(flat_idx) == 0:
        return
    # Group by flat voxel index via argsort + reduceat / bincount so each voxel gets mean(values) * w
    order = np.argsort(flat_idx, kind="quicksort")
    s_idx = flat_idx[order]
    s_val = values[order].astype(np.float64, copy=False)
    unique_idx, start_pos, counts = np.unique(s_idx, return_index=True, return_counts=True)
    sums = np.add.reduceat(s_val, start_pos)
    means = (sums / counts).astype(np.float32)

    w = float(per_stop_weight)
    tsdf_sum.ravel()[unique_idx] += means * w
    weights.ravel()[unique_idx] += w


def integrate_depth_rays_into_tsdf(
    tsdf_sum: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    trunc_m: float,
    cam_pos: np.ndarray,
    solid_endpoints: np.ndarray,
    open_endpoints: np.ndarray | None = None,
    *,
    max_surface_pts: int = 32768,
    max_free_rays: int = 6144,
    surface_weight: float = 1.0,
    free_weight: float = 1.0,
) -> None:
    """Integrate one camera stop's confirmed surface hits and free-space rays into TSDF volumes.

    - Surface points integrate ``sdf = d - z_s`` across ``[d - trunc_m, d + trunc_m]``.
    - Open rays integrate ``tsdf = +1.0`` (free air) across ``[0.05, d - trunc_m]`` so mid-air
      hallway floaters are strongly carved away by multi-view consensus.
    """
    dims = np.array(tsdf_sum.shape, dtype=np.int64)
    ny, nz = int(dims[1]), int(dims[2])
    orig = np.asarray(origin, dtype=np.float64)
    cam = np.asarray(cam_pos, dtype=np.float64)
    inv_trunc = 1.0 / max(float(trunc_m), 1e-4)

    def _to_valid_flat(pts_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.floor((pts_3d - orig) / voxel_m).astype(np.int64)
        valid = ((idx >= 0) & (idx < dims)).all(axis=1)
        if not valid.any():
            return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=bool)
        iv = idx[valid]
        flat = iv[:, 0] * (ny * nz) + iv[:, 1] * nz + iv[:, 2]
        return flat, valid

    # 1. Free-space corridor carving along [0.05 m, max(0.05, d - trunc_m)] -> tsdf = +1.0
    free_src = open_endpoints if open_endpoints is not None else solid_endpoints
    if free_src is not None and len(free_src) > 0:
        if len(free_src) > max_free_rays:
            stride = max(1, len(free_src) // max_free_rays)
            f_pts = np.asarray(free_src[::stride][:max_free_rays], dtype=np.float64)
        else:
            f_pts = np.asarray(free_src, dtype=np.float64)

        vecs = f_pts - cam[None, :]
        dists = np.linalg.norm(vecs, axis=1)
        keep = dists > (0.10 + voxel_m)
        if keep.any():
            vecs = vecs[keep]
            dists = dists[keep]
            dirs = vecs / dists[:, None]
            end_d = np.maximum(0.05, dists - float(trunc_m) * 0.90)
            max_end = float(end_d.max())
            step_m = max(voxel_m * 0.85, 0.08)
            n_steps = max(2, min(96, int(math.ceil(max_end / step_m))))
            fracs = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)

            free_flats: list[np.ndarray] = []
            for start in range(0, len(dirs), 1024):
                sub_d = dirs[start : start + 1024]
                sub_len = end_d[start : start + 1024]
                # [B, S]
                zs = 0.05 + (sub_len - 0.05)[:, None] * fracs[None, :]
                in_seg = zs < sub_len[:, None]
                samples = cam[None, None, :] + sub_d[:, None, :] * zs[:, :, None]
                pts_flat = samples[in_seg]
                if len(pts_flat) == 0:
                    continue
                fl, _ = _to_valid_flat(pts_flat)
                if len(fl) > 0:
                    free_flats.append(fl)

            if free_flats:
                uniq_free = np.unique(np.concatenate(free_flats))
                tsdf_sum.ravel()[uniq_free] += float(free_weight)
                weights.ravel()[uniq_free] += float(free_weight)

    # 2. Signed surface band integration across [d - trunc_m, d + trunc_m]
    if solid_endpoints is not None and len(solid_endpoints) > 0:
        if len(solid_endpoints) > max_surface_pts:
            stride = max(1, len(solid_endpoints) // max_surface_pts)
            s_pts = np.asarray(solid_endpoints[::stride][:max_surface_pts], dtype=np.float64)
        else:
            s_pts = np.asarray(solid_endpoints, dtype=np.float64)

        vecs = s_pts - cam[None, :]
        dists = np.linalg.norm(vecs, axis=1)
        keep = dists > 0.10
        if keep.any():
            dirs = vecs[keep] / dists[keep, None]
            d_k = dists[keep]
            # Sample 7 symmetric offsets across [-trunc_m, +trunc_m]
            offsets = np.linspace(-float(trunc_m), float(trunc_m), 7, dtype=np.float64)
            all_fl: list[np.ndarray] = []
            all_val: list[np.ndarray] = []
            for start in range(0, len(dirs), 2048):
                sub_dir = dirs[start : start + 2048]
                sub_d = d_k[start : start + 2048]
                zs = sub_d[:, None] + offsets[None, :]
                valid_z = zs > 0.05
                sdf = (-offsets)[None, :].repeat(len(sub_d), axis=0)
                tval = np.clip(sdf * inv_trunc, -1.0, 1.0)
                samples = cam[None, None, :] + sub_dir[:, None, :] * zs[:, :, None]
                pts_flat = samples[valid_z]
                val_flat = tval[valid_z]
                if len(pts_flat) == 0:
                    continue
                fl, ok = _to_valid_flat(pts_flat)
                if len(fl) > 0:
                    all_fl.append(fl)
                    all_val.append(val_flat[ok].astype(np.float32))
            if all_fl:
                _accumulate_unique_weighted(
                    tsdf_sum,
                    weights,
                    np.concatenate(all_fl),
                    np.concatenate(all_val),
                    per_stop_weight=surface_weight,
                )


def finalize_tsdf(
    tsdf_sum: np.ndarray,
    weights: np.ndarray,
    *,
    default_unobserved: float = 1.0,
) -> np.ndarray:
    """Divide accumulated ``tsdf_sum`` by ``weights`` safely (unobserved cells default to ``+1``)."""
    out = np.full(tsdf_sum.shape, float(default_unobserved), dtype=np.float32)
    obs = weights > 1e-6
    out[obs] = np.clip(tsdf_sum[obs] / weights[obs], -1.0, 1.0)
    return out


def compute_esdf(
    tsdf: np.ndarray,
    weights: np.ndarray,
    voxel_m: float,
    *,
    min_weight: float = 2.0,
    esdf_min_m: float = -0.8,
    esdf_max_m: float = 2.4,
    occupied_override: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a continuous Euclidean Signed Distance Field (meters) from the finalized TSDF."""
    occupied = (
        occupied_override.astype(bool)
        if occupied_override is not None
        else ((tsdf <= 0.0) & (weights >= float(min_weight)))
    )
    if not occupied.any():
        return np.full(tsdf.shape, float(esdf_max_m), dtype=np.float32)
    if occupied.all():
        return np.full(tsdf.shape, float(esdf_min_m), dtype=np.float32)

    d_out = ndimage.distance_transform_edt(~occupied, sampling=float(voxel_m))
    d_in = ndimage.distance_transform_edt(occupied, sampling=float(voxel_m))
    # Shift by -0.5 * voxel_m so the zero-level sits right on voxel boundaries
    esdf = (d_out - d_in).astype(np.float32)
    return np.clip(esdf, float(esdf_min_m), float(esdf_max_m))


def encode_esdf_grid(
    esdf: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    *,
    esdf_min_m: float = -0.8,
    esdf_max_m: float = 2.4,
    stats: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Quantize ESDF float32 meters to x-major ``int8`` ``[-127, 127]`` and ``zlib``-compress."""
    lo = float(esdf_min_m)
    hi = max(float(esdf_max_m), lo + 1e-4)
    scale = (hi - lo) / 254.0
    offset = 0.5 * (lo + hi)
    q = np.rint((np.clip(esdf, lo, hi) - offset) / scale)
    q_i8 = np.clip(q, -127, 127).astype(np.int8)
    compressed = zlib.compress(np.ascontiguousarray(q_i8).tobytes(), level=6)
    meta: dict[str, Any] = {
        "schema_version": "1.0",
        "encoding": "zlib_int8_xmajor",
        "origin": [round(float(x), 5) for x in origin],
        "voxel_m": float(voxel_m),
        "dims": [int(d) for d in esdf.shape],
        "esdf_min_m": round(lo, 5),
        "esdf_max_m": round(hi, 5),
        "scale": float(scale),
        "offset": float(offset),
        "stats": stats or {},
    }
    return compressed, meta


def decode_esdf_grid(compressed: bytes, meta: dict[str, Any]) -> np.ndarray:
    """Decode ``esdf_grid.bin`` back into float32 signed distances in meters."""
    dims = tuple(int(d) for d in meta["dims"])
    raw = zlib.decompress(compressed)
    q_i8 = np.frombuffer(raw, dtype=np.int8).reshape(dims)
    return (q_i8.astype(np.float32) * float(meta["scale"]) + float(meta["offset"])).astype(np.float32)


def _prune_small_mesh_islands(
    verts: np.ndarray,
    tris: np.ndarray,
    min_island_tris: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove disconnected mesh components smaller than ``min_island_tris`` triangles."""
    if min_island_tris <= 1 or len(tris) == 0 or len(verts) == 0:
        return verts, tris
    n_v = len(verts)
    rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n_v, n_v))
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return verts, tris

    tri_comp = labels[tris[:, 0]]
    comp_counts = np.bincount(tri_comp, minlength=n_comp)
    keep_comp = comp_counts >= int(min_island_tris)
    if not keep_comp.any():
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    keep_tris = tris[keep_comp[tri_comp]]
    used_verts, inv = np.unique(keep_tris.ravel(), return_inverse=True)
    new_verts = verts[used_verts]
    new_tris = inv.reshape(-1, 3).astype(np.uint32)
    return new_verts, new_tris


def extract_surface_nets_mesh(
    tsdf: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    *,
    min_weight: float = 2.0,
    min_island_tris: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a smooth zero-crossing proxy triangle mesh from TSDF via pure-NumPy Surface Nets.

    Returns ``(positions [V,3] f32, normals [V,3] f32, indices [T,3] u32)`` in ENU meters.
    Only genuine transitions between ``observed solid`` and ``observed free`` emit triangles —
    unknown outer boundaries never produce spurious shells.
    """
    nx, ny, nz = (int(d) for d in tsdf.shape)
    if nx < 3 or ny < 3 or nz < 3:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )

    observed = weights >= float(min_weight)
    solid = observed & (tsdf <= 0.0)
    free = observed & (tsdf > 0.0)

    # Identify 2x2x2 dual cells containing at least one observed solid AND one observed free corner
    has_solid = np.zeros((nx - 1, ny - 1, nz - 1), dtype=bool)
    has_free = np.zeros((nx - 1, ny - 1, nz - 1), dtype=bool)
    for dx, dy, dz in _CUBE_CORNERS:
        sl = (
            slice(int(dx), nx - 1 + int(dx)),
            slice(int(dy), ny - 1 + int(dy)),
            slice(int(dz), nz - 1 + int(dz)),
        )
        has_solid |= solid[sl]
        has_free |= free[sl]

    active_mask = has_solid & has_free
    if not active_mask.any():
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )

    cell_idx = np.argwhere(active_mask)  # [V, 3]
    n_verts = len(cell_idx)
    cell_to_vid = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_to_vid[cell_idx[:, 0], cell_idx[:, 1], cell_idx[:, 2]] = np.arange(n_verts, dtype=np.int32)

    # Average zero-crossing points across each active cell's 12 sign-changing observed edges
    pos_sum = np.zeros((n_verts, 3), dtype=np.float64)
    edge_cnt = np.zeros((n_verts,), dtype=np.int32)
    ci, cj, ck = cell_idx[:, 0], cell_idx[:, 1], cell_idx[:, 2]

    for a, b in _CUBE_EDGES:
        da, db = _CUBE_CORNERS[a], _CUBE_CORNERS[b]
        ia, ja, ka = ci + da[0], cj + da[1], ck + da[2]
        ib, jb, kb = ci + db[0], cj + db[1], ck + db[2]
        obs_both = observed[ia, ja, ka] & observed[ib, jb, kb]
        cross = obs_both & (solid[ia, ja, ka] != solid[ib, jb, kb])
        if not cross.any():
            continue
        ta = tsdf[ia[cross], ja[cross], ka[cross]].astype(np.float64)
        tb = tsdf[ib[cross], jb[cross], kb[cross]].astype(np.float64)
        denom = tb - ta
        t = np.where(np.abs(denom) > 1e-6, -ta / np.where(np.abs(denom) > 1e-6, denom, 1.0), 0.5)
        t = np.clip(t, 0.0, 1.0)
        p_local = da.astype(np.float64)[None, :] + t[:, None] * (db - da).astype(np.float64)[None, :]
        pos_sum[cross] += p_local
        edge_cnt[cross] += 1

    valid_cnt = edge_cnt > 0
    avg_local = np.full((n_verts, 3), 0.5, dtype=np.float64)
    avg_local[valid_cnt] = pos_sum[valid_cnt] / edge_cnt[valid_cnt, None]
    orig = np.asarray(origin, dtype=np.float64)
    # Voxel centers sit at (i + 0.5) * voxel_m + origin
    verts = (cell_idx.astype(np.float64) + avg_local + 0.5) * float(voxel_m) + orig
    verts_f32 = verts.astype(np.float32)

    tri_chunks: list[np.ndarray] = []

    def _emit_axis_quads(
        edge_i: np.ndarray,
        edge_j: np.ndarray,
        edge_k: np.ndarray,
        c_offsets: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
        solid_is_low: np.ndarray,
    ) -> None:
        if len(edge_i) == 0:
            return
        v0 = cell_to_vid[edge_i + c_offsets[0][0], edge_j + c_offsets[0][1], edge_k + c_offsets[0][2]]
        v1 = cell_to_vid[edge_i + c_offsets[1][0], edge_j + c_offsets[1][1], edge_k + c_offsets[1][2]]
        v2 = cell_to_vid[edge_i + c_offsets[2][0], edge_j + c_offsets[2][1], edge_k + c_offsets[2][2]]
        v3 = cell_to_vid[edge_i + c_offsets[3][0], edge_j + c_offsets[3][1], edge_k + c_offsets[3][2]]
        ok = (v0 >= 0) & (v1 >= 0) & (v2 >= 0) & (v3 >= 0)
        if not ok.any():
            return
        v0, v1, v2, v3 = v0[ok], v1[ok], v2[ok], v3[ok]
        pos_w = solid_is_low[ok]
        if pos_w.any():
            p0, p1, p2, p3 = v0[pos_w], v1[pos_w], v2[pos_w], v3[pos_w]
            tri_chunks.append(np.stack([p0, p1, p2], axis=1))
            tri_chunks.append(np.stack([p0, p2, p3], axis=1))
        neg_w = ~pos_w
        if neg_w.any():
            p0, p1, p2, p3 = v0[neg_w], v1[neg_w], v2[neg_w], v3[neg_w]
            tri_chunks.append(np.stack([p0, p2, p1], axis=1))
            tri_chunks.append(np.stack([p0, p3, p2], axis=1))

    # X-edges: (i, j, k) -> (i+1, j, k), right-hand normal (+Y x +Z = +X)
    obs_x = observed[:-1, 1:-1, 1:-1] & observed[1:, 1:-1, 1:-1]
    sol_x0 = solid[:-1, 1:-1, 1:-1]
    sol_x1 = solid[1:, 1:-1, 1:-1]
    ex = obs_x & (sol_x0 != sol_x1)
    if ex.any():
        ei, ej, ek = np.nonzero(ex)
        _emit_axis_quads(
            ei,
            ej + 1,
            ek + 1,
            ((0, -1, -1), (0, 0, -1), (0, 0, 0), (0, -1, 0)),
            sol_x0[ei, ej, ek],
        )

    # Y-edges: (i, j, k) -> (i, j+1, k), right-hand normal (+Z x +X = +Y)
    obs_y = observed[1:-1, :-1, 1:-1] & observed[1:-1, 1:, 1:-1]
    sol_y0 = solid[1:-1, :-1, 1:-1]
    sol_y1 = solid[1:-1, 1:, 1:-1]
    ey = obs_y & (sol_y0 != sol_y1)
    if ey.any():
        ei, ej, ek = np.nonzero(ey)
        _emit_axis_quads(
            ei + 1,
            ej,
            ek + 1,
            ((-1, 0, -1), (-1, 0, 0), (0, 0, 0), (0, 0, -1)),
            sol_y0[ei, ej, ek],
        )

    # Z-edges: (i, j, k) -> (i, j, k+1), right-hand normal (+X x +Y = +Z)
    obs_z = observed[1:-1, 1:-1, :-1] & observed[1:-1, 1:-1, 1:]
    sol_z0 = solid[1:-1, 1:-1, :-1]
    sol_z1 = solid[1:-1, 1:-1, 1:]
    ez = obs_z & (sol_z0 != sol_z1)
    if ez.any():
        ei, ej, ek = np.nonzero(ez)
        _emit_axis_quads(
            ei + 1,
            ej + 1,
            ek,
            ((-1, -1, 0), (0, -1, 0), (0, 0, 0), (-1, 0, 0)),
            sol_z0[ei, ej, ek],
        )

    if not tri_chunks:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )

    tris = np.concatenate(tri_chunks, axis=0).astype(np.uint32)
    verts_f32, tris = _prune_small_mesh_islands(verts_f32, tris, min_island_tris)
    if len(tris) == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
        )

    # Area-weighted smooth vertex normals
    v0 = verts_f32[tris[:, 0]].astype(np.float64)
    v1 = verts_f32[tris[:, 1]].astype(np.float64)
    v2 = verts_f32[tris[:, 2]].astype(np.float64)
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros((len(verts_f32), 3), dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    normals_f32 = np.where(norms > 1e-10, vn / np.maximum(norms, 1e-10), np.array([0.0, 0.0, 1.0])).astype(np.float32)

    return verts_f32, normals_f32, tris


def encode_tsdf_mesh(
    positions: np.ndarray,
    normals: np.ndarray,
    indices: np.ndarray,
) -> bytes:
    """Encode proxy mesh into ``zlib``-compressed ``D2MM`` binary format."""
    pos = np.ascontiguousarray(positions, dtype="<f4").reshape(-1, 3)
    nrm = np.ascontiguousarray(normals, dtype="<f4").reshape(-1, 3)
    idx = np.ascontiguousarray(indices, dtype="<u4").reshape(-1, 3)
    if len(pos) != len(nrm):
        raise ValueError("positions and normals must have the same vertex count.")
    header = _D2MM_MAGIC + struct.pack("<III", _D2MM_VERSION, len(pos), len(idx))
    payload = header + pos.tobytes() + nrm.tobytes() + idx.tobytes()
    return zlib.compress(payload, level=6)


def decode_tsdf_mesh(compressed: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode ``zlib``-compressed ``D2MM`` binary payload back into ``(positions, normals, indices)``."""
    raw = zlib.decompress(compressed)
    if len(raw) < 16 or raw[:4] != _D2MM_MAGIC:
        raise ValueError("Invalid D2MM header magic.")
    version, n_verts, n_tris = struct.unpack("<III", raw[4:16])
    if version != _D2MM_VERSION:
        raise ValueError(f"Unsupported D2MM version: {version}")
    expected = 16 + n_verts * 12 + n_verts * 12 + n_tris * 12
    if len(raw) != expected:
        raise ValueError(f"D2MM size mismatch: got {len(raw)} bytes, expected {expected}.")
    off = 16
    pos_bytes = n_verts * 12
    pos = np.frombuffer(raw, dtype="<f4", count=n_verts * 3, offset=off).reshape(n_verts, 3).copy()
    off += pos_bytes
    nrm = np.frombuffer(raw, dtype="<f4", count=n_verts * 3, offset=off).reshape(n_verts, 3).copy()
    off += pos_bytes
    idx = np.frombuffer(raw, dtype="<u4", count=n_tris * 3, offset=off).reshape(n_tris, 3).copy()
    return pos, nrm, idx


def _lock_flight_corridor_free(
    tsdf_sum: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    path_arr: np.ndarray,
    tube_radius_m: float,
    min_weight: float,
) -> np.ndarray:
    """Guarantee the flown path corridor stays strictly positive (free air) inside TSDF."""
    tube = tube_mask(tsdf_sum.shape, origin, voxel_m, path_arr, tube_radius_m)
    w_lock = np.maximum(weights[tube], float(min_weight))
    weights[tube] = w_lock
    tsdf_sum[tube] = w_lock  # mean = +1.0 (free)
    return tube


def _build_common_outputs(
    tsdf: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    eff_voxel: float,
    path_arr: np.ndarray,
    up: np.ndarray,
    config: TsdfConfig,
    extra_stats: dict[str, Any],
) -> dict[str, Any]:
    obs_solid = (tsdf <= 0.0) & (weights >= float(config.min_weight))
    # Close grazing-angle floor holes (and indoor ceilings) ONLY in legacy occupancy mask
    grid_closed, closed_info = close_floor_and_ceiling(obs_solid, origin, eff_voxel, path_arr, up=up)
    tube = tube_mask(grid_closed.shape, origin, eff_voxel, path_arr, config.tube_radius_m)

    dims_arr = np.array(grid_closed.shape, dtype=np.int64)
    p_idx = np.clip(np.floor((path_arr - origin) / eff_voxel).astype(np.int64), 0, dims_arr - 1)
    blocked_before = obs_solid[p_idx[:, 0], p_idx[:, 1], p_idx[:, 2]].copy()
    grid_final = grid_closed & ~tube

    # ESDF computed from the cleaned, tube-carved solid field so drone physics never snags
    esdf = compute_esdf(
        tsdf,
        weights,
        eff_voxel,
        min_weight=config.min_weight,
        esdf_min_m=config.esdf_min_m,
        esdf_max_m=config.esdf_max_m,
        occupied_override=grid_final,
    )
    # Surface Nets uses raw multi-view observed TSDF zero-crossing (smooth angled walls, zero blocky fill)
    mesh_pos, mesh_nrm, mesh_idx = extract_surface_nets_mesh(
        tsdf,
        weights,
        origin,
        eff_voxel,
        min_weight=config.min_weight,
        min_island_tris=config.min_island_tris,
    )

    hits = ray_hits(grid_final, origin, eff_voxel, path_arr, up=up)
    horiz_hits = hits[:, :16] if len(hits) else np.zeros((0, 16))
    stats: dict[str, Any] = {
        "voxel_m": float(eff_voxel),
        "dims": [int(d) for d in grid_final.shape],
        "solid_voxels": int(grid_final.sum()),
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
        "tsdf_mesh_verts": int(len(mesh_pos)),
        "tsdf_mesh_tris": int(len(mesh_idx)),
        "observed_voxels": int((weights >= config.min_weight).sum()),
        **extra_stats,
    }
    return {
        "grid": grid_final,
        "origin": origin,
        "tsdf": tsdf,
        "weights": weights,
        "esdf": esdf,
        "mesh": (mesh_pos, mesh_nrm, mesh_idx),
        "stats": stats,
    }


def build_tsdf_cpu_fallback(
    xyz: np.ndarray,
    opacity: np.ndarray,
    scale_max: np.ndarray,
    path_xyz: np.ndarray,
    *,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
    config: TsdfConfig = TsdfConfig(),
) -> dict[str, Any]:
    """Pure-CPU cross-OS TSDF/ESDF fallback using strict SOR filtering + free-space ray carving."""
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
        sor_keep = mean_d <= (float(mean_d.mean()) + float(config.sor_std_ratio) * float(mean_d.std()))
        pts = pts[sor_keep]

    discarded_pct = (
        round((1.0 - len(pts) / max(total_candidates, 1)) * 100.0, 2) if total_candidates > 0 else 0.0
    )

    grid0, origin = solid_voxels(
        pts.astype(np.float32),
        np.ones(len(pts), dtype=np.float32),
        np.full(len(pts), 0.1, dtype=np.float32),
        eff_voxel,
        min_opacity=0.0,
        max_scale_m=10.0,
        region=region,
    )
    tsdf_sum = np.zeros(grid0.shape, dtype=np.float32)
    weights = np.zeros(grid0.shape, dtype=np.float32)

    stops = subsample_path_stops(path_arr, max(config.stop_spacing_m, 1.0))
    if len(pts) > 0:
        pt_tree = cKDTree(pts)
        for stop in stops:
            idx_nb = pt_tree.query_ball_point(stop, r=min(config.reach_m, 7.0))
            if not idx_nb:
                continue
            ep = pts[np.asarray(idx_nb, dtype=np.int64)]
            integrate_depth_rays_into_tsdf(
                tsdf_sum,
                weights,
                origin,
                eff_voxel,
                config.trunc_m,
                stop,
                ep,
                ep,
                max_surface_pts=4096,
                max_free_rays=512,
            )
    else:
        weights[:] = float(config.min_weight)
        tsdf_sum[:] = float(config.min_weight)

    _lock_flight_corridor_free(tsdf_sum, weights, origin, eff_voxel, path_arr, config.tube_radius_m, config.min_weight)
    tsdf = finalize_tsdf(tsdf_sum, weights, default_unobserved=1.0)
    return _build_common_outputs(
        tsdf,
        weights,
        origin,
        eff_voxel,
        path_arr,
        up,
        config,
        {
            "mode": "tsdf_cpu_fallback",
            "stops_rendered": int(len(stops)),
            "discarded_noise_pct": discarded_pct,
            "peak_vram_mb": 0.0,
        },
    )


def _run_gpu_tsdf_pass(
    scene: Any,
    path_arr: np.ndarray,
    stops: np.ndarray,
    origin: np.ndarray,
    dims: tuple[int, int, int],
    eff_voxel: float,
    config: TsdfConfig,
    dev: Any,
    *,
    max_spread_m: float,
    max_incidence_deg: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    import gsplat
    import torch

    tsdf_sum = np.zeros(dims, dtype=np.float32)
    weights = np.zeros(dims, dtype=np.float32)
    cos_thresh = math.cos(math.radians(max_incidence_deg))

    face_px = int(config.face_px)
    half = face_px / 2.0
    K = torch.tensor([[half, 0.0, half], [0.0, half, half], [0.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
    lin = (torch.arange(face_px, dtype=torch.float32, device=dev) + 0.5 - half) / half
    vv, uu = torch.meshgrid(lin, lin, indexing="ij")
    rays = torch.stack([uu, vv, torch.ones_like(uu)], dim=-1)
    faces = torch.tensor(_CUBE_FACES, dtype=torch.float32, device=dev)
    ones_col = torch.ones((scene.num_gaussians,), dtype=torch.float32, device=dev)

    total_pixels = 0
    accepted_pixels = 0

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
                solid_ok = in_range & (spread <= max_spread_m) & (cos_inc >= cos_thresh)
                open_ok = in_range & (spread <= config.open_spread_m)

                total_pixels += int(face_px * face_px)
                accepted_pixels += int(solid_ok.sum().item())

                if solid_ok.any():
                    stop_solid_chunks.append((local[solid_ok] @ face + pos).cpu().numpy())
                if open_ok.any():
                    stop_open_chunks.append((local[open_ok] @ face + pos).cpu().numpy())

            s_all = np.concatenate(stop_solid_chunks, axis=0) if stop_solid_chunks else np.empty((0, 3), dtype=np.float32)
            o_all = np.concatenate(stop_open_chunks, axis=0) if stop_open_chunks else np.empty((0, 3), dtype=np.float32)

            integrate_depth_rays_into_tsdf(
                tsdf_sum,
                weights,
                origin,
                eff_voxel,
                config.trunc_m,
                stop_np,
                s_all,
                o_all,
                max_surface_pts=config.max_surface_pts_per_stop,
                max_free_rays=config.max_free_rays_per_stop,
            )

    discarded_pct = round((1.0 - accepted_pixels / max(total_pixels, 1)) * 100.0, 2) if total_pixels > 0 else 0.0
    return tsdf_sum, weights, discarded_pct


def build_tsdf_from_ply_gpu(
    ply_path: Path | str,
    path_xyz: np.ndarray,
    *,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
    config: TsdfConfig = TsdfConfig(),
    device: str = "cuda:0",
    cpu_only: bool = False,
) -> dict[str, Any]:
    """Build TSDF, ESDF, Surface Nets proxy mesh, and backward-compatible occupancy grid."""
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
        return build_tsdf_cpu_fallback(xyz, opacity, scale_max, path_arr, up=up, config=config)

    import torch

    from d2m.foveated.scene import GPUSceneBuffer

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.set_device(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    eff_voxel, origin, dims = _resolve_grid_bounds(path_arr, config.voxel_m, config.margin_m, config.max_cells)
    stops = subsample_path_stops(path_arr, config.stop_spacing_m)
    eff_trunc = max(float(config.trunc_m), eff_voxel * 2.5)
    scene = None
    peak_vram_mb = 0.0
    retried = False
    used_spread = float(config.max_spread_m)
    used_inc = float(config.max_incidence_deg)

    try:
        scene = GPUSceneBuffer.from_ply(ply_path, device=dev)
        tsdf_sum, weights, discarded_pct = _run_gpu_tsdf_pass(
            scene,
            path_arr,
            stops,
            origin,
            dims,
            eff_voxel,
            config,
            dev,
            max_spread_m=used_spread,
            max_incidence_deg=used_inc,
        )

        # Adaptive Spirula retry if wall coverage is very sparse on pass 1
        tsdf_tmp = finalize_tsdf(tsdf_sum, weights, default_unobserved=1.0)
        obs_solid_tmp = (tsdf_tmp <= 0.0) & (weights >= float(config.min_weight))
        hits_tmp = ray_hits(obs_solid_tmp, origin, eff_voxel, path_arr, up=up)
        horiz_tmp = hits_tmp[:, :16] if len(hits_tmp) else np.zeros((0, 16))
        ray_hit_tmp = float((~np.isnan(horiz_tmp)).mean() * 100.0) if horiz_tmp.size else 0.0

        if ray_hit_tmp < 25.0 and (used_spread < 0.14 or used_inc < 76.0):
            retried = True
            used_spread = max(used_spread, 0.14)
            used_inc = max(used_inc, 76.0)
            tsdf_sum, weights, discarded_pct = _run_gpu_tsdf_pass(
                scene,
                path_arr,
                stops,
                origin,
                dims,
                eff_voxel,
                config,
                dev,
                max_spread_m=used_spread,
                max_incidence_deg=used_inc,
            )

        if dev.type == "cuda":
            peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev)) / 1e6, 1)
    finally:
        if scene is not None:
            del scene
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    _lock_flight_corridor_free(tsdf_sum, weights, origin, eff_voxel, path_arr, config.tube_radius_m, config.min_weight)
    tsdf = finalize_tsdf(tsdf_sum, weights, default_unobserved=1.0)
    return _build_common_outputs(
        tsdf,
        weights,
        origin,
        eff_voxel,
        path_arr,
        up,
        TsdfConfig(**{**config.__dict__, "trunc_m": eff_trunc}),
        {
            "mode": "tsdf_gpu",
            "stops_rendered": int(len(stops)),
            "discarded_noise_pct": discarded_pct,
            "peak_vram_mb": peak_vram_mb,
            "adaptive_retry": retried,
            "max_spread_used_m": used_spread,
            "max_incidence_used_deg": used_inc,
        },
    )
