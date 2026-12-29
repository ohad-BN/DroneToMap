"""Clean-room 3D voxel occupancy collision grid builder & bitset codec (M3.3).

Cleanly adapted from the legacy ``drone360/collision.py`` algorithm:
  1. Filter opaque, compact Gaussians inside ``path`` bounding region.
  2. Prune isolated floater voxel clusters via 26-neighbor flood fill.
  3. Close grazing-angle holes in the floor and (indoors) ceiling.
  4. Dilate solid occupancy by 1 voxel to seal thin-wall pinholes.
  5. Carve a guaranteed-free tube around the flown trajectory (``path.json``).
  6. Export ``collision_grid.bin`` (x-major ``packbits`` + ``zlib``) + ``collision_meta.json``.
"""
from __future__ import annotations

import zlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

_N26 = np.array(
    [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) != (0, 0, 0)
    ],
    dtype=np.int64,
)

_PLY_DTYPE_MAP: dict[str, str] = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "ushort": "<u2",
    "uint16": "<u2",
    "short": "<i2",
    "int16": "<i2",
    "uint": "<u4",
    "uint32": "<u4",
    "int": "<i4",
    "int32": "<i4",
}


def load_ply_collision_points(
    ply_path: Path | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ``(xyz [N,3], opacity [N] in 0..1, scale_max [N] in meters)`` from a 3DGS ``.ply``."""
    p = Path(ply_path)
    with p.open("rb") as f:
        header_lines: list[str] = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Unexpected EOF reading PLY header: {p}")
            text = line.decode("ascii", errors="strict").strip()
            header_lines.append(text)
            if text == "end_header":
                break

        fmt = ""
        n_verts = 0
        in_vertex = False
        props: list[tuple[str, str]] = []
        for ln in header_lines:
            parts = ln.split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_verts = int(parts[2])
            elif parts[0] == "property" and in_vertex:
                props.append((parts[1], parts[2]))

        if fmt != "binary_little_endian":
            raise ValueError(f"Unsupported PLY format {fmt!r}; expected binary_little_endian.")
        if n_verts <= 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        dtype = np.dtype([(name, _PLY_DTYPE_MAP[ptype]) for ptype, name in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts)

    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    opa_raw = arr["opacity"].astype(np.float32)
    # Standard 3DGS stores logit opacity; clamp before sigmoid to avoid overflow
    opacity = 1.0 / (1.0 + np.exp(-np.clip(opa_raw, -20.0, 20.0)))
    s0 = np.exp(np.clip(arr["scale_0"].astype(np.float32), -12.0, 4.0))
    s1 = np.exp(np.clip(arr["scale_1"].astype(np.float32), -12.0, 4.0))
    s2 = np.exp(np.clip(arr["scale_2"].astype(np.float32), -12.0, 4.0))
    scale_max = np.maximum(np.maximum(s0, s1), s2)
    return xyz, opacity.astype(np.float32), scale_max.astype(np.float32)


def solid_voxels(
    xyz: np.ndarray,
    opacity: np.ndarray,
    scale_max: np.ndarray,
    voxel_m: float,
    *,
    min_opacity: float = 0.5,
    max_scale_m: float = 1.0,
    region: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Voxelize compact opaque Gaussian centers inside ``region = (low, high)``."""
    keep = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(opacity)
        & np.isfinite(scale_max)
        & (opacity > float(min_opacity))
        & (scale_max < float(max_scale_m))
    )
    if region is not None:
        keep &= ((xyz >= region[0]) & (xyz <= region[1])).all(axis=1)

    pts = xyz[keep]
    if len(pts) == 0:
        fallback = np.asarray(region[0] if region is not None else [0.0, 0.0, 0.0], dtype=np.float64)
        lo = np.floor(fallback / voxel_m).astype(np.int64) - 2
        grid = np.zeros((5, 5, 5), dtype=bool)
        return grid, lo * voxel_m

    k = np.floor(pts / voxel_m).astype(np.int64)
    lo = k.min(axis=0) - 2
    hi = k.max(axis=0) + 3
    dims = np.maximum(hi - lo, 1)
    grid = np.zeros(tuple(int(d) for d in dims), dtype=bool)
    idx = k - lo
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return grid, lo.astype(np.float64) * voxel_m


def drop_small_groups(grid: np.ndarray, min_voxels: int) -> np.ndarray:
    """Remove 26-connected solid voxel clusters smaller than ``min_voxels``."""
    if min_voxels <= 1 or not grid.any():
        return grid.copy()
    out = np.zeros_like(grid, dtype=bool)
    seen = np.zeros_like(grid, dtype=bool)
    dims = np.array(grid.shape, dtype=np.int64)
    for start in map(tuple, np.argwhere(grid)):
        if seen[start]:
            continue
        seen[start] = True
        comp: list[tuple[int, int, int]] = [start]
        q: deque[tuple[int, int, int]] = deque([start])
        while q:
            cx, cy, cz = q.popleft()
            nb = np.array([cx, cy, cz], dtype=np.int64) + _N26
            valid = ((nb >= 0) & (nb < dims)).all(axis=1)
            for nx_i, ny_i, nz_i in nb[valid]:
                nt = (int(nx_i), int(ny_i), int(nz_i))
                if grid[nt] and not seen[nt]:
                    seen[nt] = True
                    comp.append(nt)
                    q.append(nt)
        if len(comp) >= min_voxels:
            coords = np.asarray(comp, dtype=np.int64)
            out[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    return out


def grow_voxels(grid: np.ndarray, steps: int = 1) -> np.ndarray:
    """Dilate solid voxels by ``steps`` cells (6-neighborhood)."""
    g = grid.copy()
    for _ in range(max(0, int(steps))):
        h = g.copy()
        for ax in range(3):
            h[(slice(None),) * ax + (slice(1, None),)] |= g[(slice(None),) * ax + (slice(None, -1),)]
            h[(slice(None),) * ax + (slice(None, -1),)] |= g[(slice(None),) * ax + (slice(1, None),)]
        g = h
    return g


def _fill_height_holes(h: np.ndarray, pick: Any) -> np.ndarray:
    h = h.copy()
    for _ in range(sum(h.shape)):
        nan = np.isnan(h)
        if not nan.any() or nan.all():
            break
        nb = np.full(h.shape, np.nan)
        for sh, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            r = np.roll(h, sh, ax)
            edge: list[Any] = [slice(None), slice(None)]
            edge[ax] = 0 if sh == 1 else -1
            r[tuple(edge)] = np.nan
            nb = pick(nb, r)
        h[nan] = nb[nan]
    return h


def close_floor_and_ceiling(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    path: np.ndarray,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> tuple[np.ndarray, dict[str, int]]:
    """Fill grazing-angle holes in the floor and (when detected indoors) the ceiling."""
    u = np.asarray(up, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    ax = int(np.abs(u).argmax())
    info = {"floor_filled": 0, "ceiling_filled": 0}
    if abs(u[ax]) < 0.9 or len(path) == 0:
        return grid, info

    sign = 1 if u[ax] > 0 else -1
    g = np.moveaxis(grid, ax, -1)
    if sign < 0:
        g = g[..., ::-1]

    o2 = np.delete(np.asarray(origin, dtype=np.float64), ax)
    p2 = np.delete(path, ax, axis=1)
    ph = (
        sign * (path[:, ax] - origin[ax])
        if sign > 0
        else (origin[ax] + grid.shape[ax] * voxel_m - path[:, ax])
    ) / voxel_m

    nx, ny, nz = g.shape
    ci, cj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    cen = np.stack([ci, cj], axis=-1) * voxel_m + voxel_m * 0.5 + o2

    best = np.full((nx, ny), np.inf)
    href = np.zeros((nx, ny))
    for q, h in zip(p2, ph):
        d = np.linalg.norm(cen - q, axis=-1)
        m = d < best
        best[m] = d[m]
        href[m] = h

    k = np.arange(nz)[None, None, :]
    below = g & (k < href[..., None])
    above = g & (k > href[..., None])
    floor = np.where(below.any(-1), nz - 1 - np.argmax(below[..., ::-1], axis=-1), np.nan).astype(float)
    ceil = np.where(above.any(-1), np.argmax(above, axis=-1), np.nan).astype(float)

    out = g.copy()
    filled_floor = _fill_height_holes(floor, np.fmin)
    new_floor = np.isnan(floor) & ~np.isnan(filled_floor)
    out[ci[new_floor], cj[new_floor], filled_floor[new_floor].astype(int)] = True
    info["floor_filled"] = int(new_floor.sum())

    near = best < 5.0
    if near.any() and (~np.isnan(ceil[near])).mean() > 0.5:
        filled_ceil = _fill_height_holes(ceil, np.fmax)
        new_ceil = np.isnan(ceil) & ~np.isnan(filled_ceil)
        out[ci[new_ceil], cj[new_ceil], filled_ceil[new_ceil].astype(int)] = True
        info["ceiling_filled"] = int(new_ceil.sum())

    if sign < 0:
        out = out[..., ::-1]
    return np.moveaxis(out, -1, ax), info


def _dense_path(path: np.ndarray, step: float) -> np.ndarray:
    if len(path) <= 1:
        return path
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / max(step, 1e-4))))
        pts.extend(a + (b - a) * t for t in np.linspace(0.0, 1.0, n + 1)[1:])
    return np.asarray(pts, dtype=np.float64)


def tube_mask(
    shape: tuple[int, int, int],
    origin: np.ndarray,
    voxel_m: float,
    path: np.ndarray,
    radius_m: float,
) -> np.ndarray:
    """Boolean mask of voxels within ``radius_m`` of the densely sampled trajectory."""
    m = np.zeros(shape, dtype=bool)
    if len(path) == 0 or radius_m <= 0.0:
        return m
    r = int(np.ceil(radius_m / voxel_m))
    rng = range(-r, r + 1)
    off = np.array([(i, j, k) for i in rng for j in rng for k in rng], dtype=np.int64)
    dims = np.array(shape, dtype=np.int64)
    for p in _dense_path(path, voxel_m * 0.5):
        c = np.floor((p - origin) / voxel_m).astype(np.int64) + off
        cen = (c + 0.5) * voxel_m + origin
        keep = (np.linalg.norm(cen - p, axis=1) <= radius_m) & ((c >= 0) & (c < dims)).all(axis=1)
        c_keep = c[keep]
        if len(c_keep):
            m[c_keep[:, 0], c_keep[:, 1], c_keep[:, 2]] = True
    return m


def ray_hits(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    path: np.ndarray,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
    *,
    max_dist_m: float = 40.0,
    every: int = 4,
) -> np.ndarray:
    """First-hit distance of 16 level rays + up/down rays sampled along ``path``."""
    if len(path) == 0:
        return np.zeros((0, 18), dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    a = np.cross(u, np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0]))
    a /= max(float(np.linalg.norm(a)), 1e-8)
    b = np.cross(u, a)
    dirs = np.array(
        [np.cos(t) * a + np.sin(t) * b for t in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)]
        + [u, -u],
        dtype=np.float64,
    )
    s = np.arange(voxel_m * 0.5, max_dist_m, voxel_m * 0.5)
    dims = np.array(grid.shape, dtype=np.int64)
    samples = path[:: max(1, int(every))]
    out = np.full((len(samples), len(dirs)), np.nan, dtype=np.float64)
    for i, p in enumerate(samples):
        pts = p[None, None] + dirs[:, None] * s[None, :, None]
        idx = np.floor((pts - origin) / voxel_m).astype(np.int64)
        inside = ((idx >= 0) & (idx < dims)).all(axis=2)
        hit = np.zeros(inside.shape, dtype=bool)
        if inside.any():
            in_coords = idx[inside]
            hit[inside] = grid[in_coords[:, 0], in_coords[:, 1], in_coords[:, 2]]
        first = hit.argmax(axis=1)
        out[i] = np.where(hit.any(axis=1), s[first], np.nan)
    return out


def build_collision_grid(
    xyz: np.ndarray,
    opacity: np.ndarray,
    scale_max: np.ndarray,
    path_xyz: np.ndarray,
    *,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
    voxel_m: float = 0.20,
    min_opacity: float = 0.50,
    max_scale_m: float = 1.0,
    min_group: int = 50,
    grow_steps: int = 1,
    tube_radius_m: float = 0.55,
    margin_m: float = 15.0,
    max_cells: float = 6e7,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a cleaned, tube-carved 3D voxel collision grid and self-check stats."""
    path_arr = np.asarray(path_xyz, dtype=np.float64)
    if path_arr.ndim != 2 or path_arr.shape[1] != 3 or len(path_arr) == 0:
        raise ValueError("path_xyz must be a non-empty (N, 3) array.")

    eff_voxel = float(voxel_m)
    region = (path_arr.min(axis=0) - margin_m, path_arr.max(axis=0) + margin_m)
    while float(np.prod(np.maximum((region[1] - region[0]) / eff_voxel, 1.0))) > max_cells:
        eff_voxel = round(eff_voxel * 1.25, 3)

    grid, origin = solid_voxels(
        xyz,
        opacity,
        scale_max,
        eff_voxel,
        min_opacity=min_opacity,
        max_scale_m=max_scale_m,
        region=region,
    )
    grid = drop_small_groups(grid, min_group)
    grid, closed_info = close_floor_and_ceiling(grid, origin, eff_voxel, path_arr, up=up)
    grid = grow_voxels(grid, grow_steps)

    tube = tube_mask(grid.shape, origin, eff_voxel, path_arr, tube_radius_m)
    dims = np.array(grid.shape, dtype=np.int64)
    pts = np.clip(np.floor((path_arr - origin) / eff_voxel).astype(np.int64), 0, dims - 1)
    blocked_before = grid[pts[:, 0], pts[:, 1], pts[:, 2]]
    grid &= ~tube

    hits = ray_hits(grid, origin, eff_voxel, path_arr, up=up)
    horiz_hits = hits[:, :16] if len(hits) else np.zeros((0, 16))
    stats: dict[str, Any] = {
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
    }
    return grid, origin, stats


def encode_collision_grid(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    stats: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Pack x-major boolean grid with ``np.packbits`` + ``zlib`` deflate."""
    packed = np.packbits(np.ascontiguousarray(grid, dtype=np.uint8).ravel(), bitorder="big").tobytes()
    compressed = zlib.compress(packed, level=9)
    meta: dict[str, Any] = {
        "schema_version": "1.0",
        "encoding": "zlib_packbits_xmajor_msb",
        "origin": [round(float(x), 5) for x in origin],
        "voxel_m": float(voxel_m),
        "dims": [int(d) for d in grid.shape],
        "stats": stats or {},
    }
    return compressed, meta


def decode_collision_grid(compressed: bytes, meta: dict[str, Any]) -> np.ndarray:
    """Decode ``collision_grid.bin`` back into a 3D boolean array."""
    dims = tuple(int(d) for d in meta["dims"])
    n = int(np.prod(dims))
    raw = zlib.decompress(compressed)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")[:n]
    return bits.reshape(dims).astype(bool)
