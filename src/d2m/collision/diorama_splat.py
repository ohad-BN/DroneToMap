"""Pure-CPU sky/cloud-stripped 3DGS diorama ``.splat`` extractor (M4.10).

Reads ``scene.splat`` (preferred, fast ~50 MB read) or falls back to binary little-endian
``splat.ply`` (cross-OS, zero CUDA/PyTorch/Spirula dependency), strips far-field sky domes,
low-opacity haze, giant bloated cloud Gaussians, overhead zenith sky-color patches, and
isolated floating air specks, caps to ``max_splats`` ranked by **crisp importance**
(``alpha / (1 + max_scale)``), and writes standard 32-byte ``diorama.splat`` plus
``diorama_meta.json`` atomically.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from d2m.collision.voxel_grid import _PLY_DTYPE_MAP, decode_collision_grid

DIORAMA_SPLAT_FILE = "diorama.splat"
DIORAMA_META_FILE = "diorama_meta.json"
DIORAMA_META_VERSION = 1
_SH_C0 = 0.28209479177387814

SPLAT_DTYPE = np.dtype(
    [
        ("pos", "<f4", (3,)),
        ("scale", "<f4", (3,)),
        ("rgba", "u1", (4,)),
        ("rot", "u1", (4,)),
    ]
)

_VOXEL_OFFSET_27: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


@dataclass(frozen=True)
class DioramaBounds:
    """Tight ENU bounding box & detected vertical levels for the miniature diorama."""

    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float
    floor_z: float
    ceiling_z: float | None
    is_indoor: bool
    path_p75_z: float
    default_cut_z: float

    def to_crop_dict(self) -> dict[str, list[float]]:
        return {
            "min": [round(self.min_x, 4), round(self.min_y, 4), round(self.min_z, 4)],
            "max": [round(self.max_x, 4), round(self.max_y, 4), round(self.max_z, 4)],
        }


def _atomic_write_bytes(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    raw = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return _atomic_write_bytes(path, raw)


def read_splat_records(path: Path | str) -> np.ndarray:
    """Read standard 32-byte ``.splat`` records as a structured NumPy array."""
    p = Path(path)
    byte_size = p.stat().st_size
    if byte_size == 0:
        return np.zeros((0,), dtype=SPLAT_DTYPE)
    if byte_size % SPLAT_DTYPE.itemsize != 0:
        raise ValueError(
            f"Invalid .splat size ({byte_size} bytes is not a multiple of {SPLAT_DTYPE.itemsize}): {p}"
        )
    return np.fromfile(p, dtype=SPLAT_DTYPE)


def read_ply_as_splat_records(path: Path | str) -> np.ndarray:
    """Read a binary little-endian 3DGS ``.ply`` into standard 32-byte ``.splat`` records."""
    p = Path(path)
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
            return np.zeros((0,), dtype=SPLAT_DTYPE)

        dtype = np.dtype([(name, _PLY_DTYPE_MAP[ptype]) for ptype, name in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts)

    n = int(len(arr))
    records = np.empty(n, dtype=SPLAT_DTYPE)
    names = set(arr.dtype.names or ())

    records["pos"] = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype("<f4")

    if {"scale_0", "scale_1", "scale_2"} <= names:
        log_s = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1).astype(np.float32)
        records["scale"] = np.exp(np.clip(log_s, -20.0, 10.0)).astype("<f4")
    else:
        records["scale"] = np.full((n, 3), 0.05, dtype="<f4")

    if {"f_dc_0", "f_dc_1", "f_dc_2"} <= names:
        dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1).astype(np.float32)
        rgb_01 = np.clip(0.5 + _SH_C0 * dc, 0.0, 1.0)
        records["rgba"][:, :3] = np.clip(np.round(rgb_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    elif {"red", "green", "blue"} <= names:
        records["rgba"][:, 0] = arr["red"].astype(np.uint8)
        records["rgba"][:, 1] = arr["green"].astype(np.uint8)
        records["rgba"][:, 2] = arr["blue"].astype(np.uint8)
    else:
        records["rgba"][:, :3] = 200

    if "opacity" in names:
        opa_raw = arr["opacity"].astype(np.float32)
        alpha_01 = 1.0 / (1.0 + np.exp(-np.clip(opa_raw, -20.0, 20.0)))
        records["rgba"][:, 3] = np.clip(np.round(alpha_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        records["rgba"][:, 3] = 255

    if {"rot_0", "rot_1", "rot_2", "rot_3"} <= names:
        q = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=1).astype(np.float32)
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        good = norms[:, 0] > 1.0e-8
        q_norm = np.zeros_like(q)
        q_norm[:, 0] = 1.0
        q_norm[good] = q[good] / norms[good]
        records["rot"] = np.clip(np.round(q_norm * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    else:
        records["rot"][:, 0] = 255
        records["rot"][:, 1:] = 128

    return records


def _load_path_xyz(run_dir: Path) -> np.ndarray:
    p = run_dir / "path.json"
    if not p.is_file():
        return np.zeros((0, 3), dtype=np.float32)
    data = json.loads(p.read_text(encoding="utf-8"))
    frames = data.get("frames") or data.get("samples") or []
    pts = []
    for f in frames:
        pos = f.get("pos") or f.get("position")
        if pos is not None and len(pos) == 3:
            pts.append((float(pos[0]), float(pos[1]), float(pos[2])))
    if not pts:
        return np.zeros((0, 3), dtype=np.float32)
    arr = np.asarray(pts, dtype=np.float32)
    return arr[np.isfinite(arr).all(axis=1)]


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_optional_solid_grid(
    run_dir: Path, collision_meta: dict[str, Any] | None
) -> tuple[np.ndarray, np.ndarray, float] | None:
    grid_path = run_dir / "collision_grid.bin"
    if collision_meta is None or not grid_path.is_file():
        return None
    try:
        origin = np.asarray(collision_meta["origin"], dtype=np.float32)
        voxel_m = float(collision_meta["voxel_m"])
        grid = decode_collision_grid(grid_path.read_bytes(), collision_meta)
        return grid, origin, voxel_m
    except Exception:
        return None


def _detect_floor_ceiling(
    path_xyz: np.ndarray,
    solid_tuple: tuple[np.ndarray, np.ndarray, float] | None,
    tactical_map: dict[str, Any] | None,
) -> tuple[float, float | None, bool, float | None]:
    """Return ``(floor_z, ceiling_z, is_indoor, solid_p98_z)``."""
    floor_z: float | None = None
    ceiling_z: float | None = None
    is_indoor = False
    solid_p98_z: float | None = None

    if tactical_map and isinstance(tactical_map.get("floors"), list) and tactical_map["floors"]:
        f0 = tactical_map["floors"][0]
        if isinstance(f0.get("floor_z"), (int, float)):
            floor_z = float(f0["floor_z"])
        if f0.get("ceiling_z") is not None and isinstance(f0.get("ceiling_z"), (int, float)):
            ceiling_z = float(f0["ceiling_z"])
        is_indoor = bool(tactical_map.get("is_indoor", False))

    if solid_tuple is not None:
        grid, origin, voxel_m = solid_tuple
        nx, ny, nz = grid.shape
        # Solid Z percentile (subsample stride for speed on large grids)
        stride = max(1, max(nx, ny) // 160)
        sub = grid[::stride, ::stride, :]
        solid_z_counts = sub.sum(axis=(0, 1)).astype(np.int64)
        total_solid = int(solid_z_counts.sum())
        if total_solid > 0:
            z_centers = origin[2] + (np.arange(nz, dtype=np.float32) + 0.5) * voxel_m
            if floor_z is None:
                if len(path_xyz) > 0:
                    avg_pz = float(path_xyz[:, 2].mean())
                    below = z_centers < avg_pz - 0.15
                    if below.any():
                        masked = np.where(below, solid_z_counts, 0)
                        best_k = int(masked.argmax())
                        if masked[best_k] > 0:
                            floor_z = float(z_centers[best_k])
                if floor_z is None:
                    best_k = int(solid_z_counts.argmax())
                    floor_z = float(z_centers[best_k])

            cdf = np.cumsum(solid_z_counts) / float(total_solid)
            p98_idx = int(np.searchsorted(cdf, 0.98))
            p98_idx = min(max(p98_idx, 0), nz - 1)
            solid_p98_z = float(z_centers[p98_idx])

            # Confirm indoor ceiling overhead along the flight path when tactical_map didn't supply one
            if ceiling_z is None and len(path_xyz) > 0 and floor_z is not None:
                sample_step = max(1, len(path_xyz) // 48)
                min_cz = floor_z + 1.5
                max_cz = floor_z + 6.0
                k0 = max(0, int(np.floor((min_cz - origin[2]) / voxel_m)))
                k1 = min(nz - 1, int(np.ceil((max_cz - origin[2]) / voxel_m)))
                sampled = 0
                hits = 0
                hit_zs: list[float] = []
                for p in path_xyz[::sample_step]:
                    ci = int(np.floor((p[0] - origin[0]) / voxel_m))
                    cj = int(np.floor((p[1] - origin[1]) / voxel_m))
                    if ci < 0 or cj < 0 or ci >= nx or cj >= ny:
                        continue
                    sampled += 1
                    col = grid[ci, cj, k0 : k1 + 1]
                    zs = z_centers[k0 : k1 + 1]
                    mask = (col > 0) & (zs > float(p[2]) + 0.2)
                    if mask.any():
                        hits += 1
                        hit_zs.append(float(zs[np.argmax(mask)] - 0.5 * voxel_m))
                if sampled > 0 and (hits / sampled) > 0.5:
                    is_indoor = True
                    hit_zs.sort()
                    ceiling_z = hit_zs[len(hit_zs) // 2]

    if floor_z is None:
        floor_z = float(path_xyz[:, 2].min() - 1.2) if len(path_xyz) > 0 else 0.0

    return floor_z, ceiling_z, is_indoor, solid_p98_z


def compute_diorama_bounds(
    path_xyz: np.ndarray,
    collision_meta: dict[str, Any] | None = None,
    tactical_map: dict[str, Any] | None = None,
    solid_tuple: tuple[np.ndarray, np.ndarray, float] | None = None,
    *,
    margin_xy_m: float = 6.0,
    floor_pad_m: float = 0.6,
    roof_pad_m: float = 0.6,
    outdoor_headroom_m: float = 4.0,
) -> DioramaBounds:
    """Compute tight sky-free ENU bounds for the diorama crop box."""
    floor_z, ceiling_z, is_indoor, solid_p98_z = _detect_floor_ceiling(
        path_xyz, solid_tuple, tactical_map
    )

    if len(path_xyz) > 0:
        min_x = float(path_xyz[:, 0].min()) - float(margin_xy_m)
        max_x = float(path_xyz[:, 0].max()) + float(margin_xy_m)
        min_y = float(path_xyz[:, 1].min()) - float(margin_xy_m)
        max_y = float(path_xyz[:, 1].max()) + float(margin_xy_m)
        path_p75_z = float(np.percentile(path_xyz[:, 2], 75))
        path_max_z = float(path_xyz[:, 2].max())
    elif collision_meta is not None:
        ox, oy, oz = (float(v) for v in collision_meta["origin"])
        nx, ny, nz = (int(v) for v in collision_meta["dims"])
        vm = float(collision_meta["voxel_m"])
        min_x, max_x = ox, ox + nx * vm
        min_y, max_y = oy, oy + ny * vm
        path_p75_z = floor_z + 2.0
        path_max_z = oz + nz * vm
    else:
        min_x, max_x = -8.0, 8.0
        min_y, max_y = -8.0, 8.0
        path_p75_z = floor_z + 2.0
        path_max_z = floor_z + 6.0

    # Tighten XY bounds against tactical_map bounds when present (+ generous context pad)
    if tactical_map and isinstance(tactical_map.get("bounds_enu"), dict):
        tb = tactical_map["bounds_enu"]
        try:
            pad_t = 4.0
            t_min_x = float(tb["min_x"]) - pad_t
            t_max_x = float(tb["max_x"]) + pad_t
            t_min_y = float(tb["min_y"]) - pad_t
            t_max_y = float(tb["max_y"]) + pad_t
            min_x = max(min_x, min(t_min_x, min_x + margin_xy_m))
            max_x = min(max_x, max(t_max_x, max_x - margin_xy_m))
            min_y = max(min_y, min(t_min_y, min_y + margin_xy_m))
            max_y = min(max_y, max(t_max_y, max_y - margin_xy_m))
        except Exception:
            pass

    min_z = floor_z - float(floor_pad_m)
    if is_indoor and ceiling_z is not None:
        max_z = max(min_z + 2.0, ceiling_z + float(roof_pad_m))
        default_cut_z = max(floor_z + 0.8, ceiling_z - 0.35)
    else:
        cap_from_path = path_max_z + float(outdoor_headroom_m)
        if solid_p98_z is not None:
            max_z = max(min_z + 2.5, min(cap_from_path, solid_p98_z + 1.5))
            # Never crop below actual drone flight path peak + 1.0 m
            max_z = max(max_z, path_max_z + 1.0)
        else:
            max_z = max(min_z + 2.5, cap_from_path)
        default_cut_z = max_z

    if max_x < min_x + 1.0:
        max_x = min_x + 1.0
    if max_y < min_y + 1.0:
        max_y = min_y + 1.0
    if max_z < min_z + 1.0:
        max_z = min_z + 1.0

    return DioramaBounds(
        min_x=min_x,
        max_x=max_x,
        min_y=min_y,
        max_y=max_y,
        min_z=min_z,
        max_z=max_z,
        floor_z=floor_z,
        ceiling_z=ceiling_z,
        is_indoor=is_indoor,
        path_p75_z=path_p75_z,
        default_cut_z=min(default_cut_z, max_z),
    )


def _pack_voxel_keys(ijk: np.ndarray) -> np.ndarray:
    """Pack integer 3D indices (shifted positive) into collision-free uint64 keys."""
    ix = ijk[:, 0].astype(np.uint64)
    iy = ijk[:, 1].astype(np.uint64)
    iz = ijk[:, 2].astype(np.uint64)
    return (ix << np.uint64(42)) | (iy << np.uint64(21)) | iz


def _filter_isolated_floaters(
    pos: np.ndarray, *, cell_m: float = 0.40, min_neighbors: int = 3
) -> np.ndarray:
    """Boolean mask keeping points with >= ``min_neighbors`` splats in their 3x3x3 cell hood."""
    n = len(pos)
    if n == 0 or cell_m <= 0.0 or min_neighbors <= 1:
        return np.ones((n,), dtype=bool)

    mins = pos.min(axis=0)
    ijk = np.floor((pos - mins) / float(cell_m)).astype(np.int64)
    # Offset by +1 so neighbor shifts (-1) stay strictly non-negative
    ijk += 1
    # Guard uint64 21-bit pack ceiling (~2M cells per axis)
    if int(ijk.max()) >= (1 << 20):
        return np.ones((n,), dtype=bool)

    keys = _pack_voxel_keys(ijk)
    uniq_keys, inv, uniq_counts = np.unique(keys, return_inverse=True, return_counts=True)
    num_u = len(uniq_keys)

    # Accumulate 26-neighbor + self counts via vectorized searchsorted
    u_pos = np.empty((num_u, 3), dtype=np.int64)
    # Recover unique ijk cleanly via first occurrence
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    first_mask = np.ones(n, dtype=bool)
    first_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
    first_idx = order[first_mask]
    u_pos[:] = ijk[first_idx]

    hood = np.zeros(num_u, dtype=np.int64)
    for dx, dy, dz in _VOXEL_OFFSET_27:
        shifted = u_pos.copy()
        shifted[:, 0] += dx
        shifted[:, 1] += dy
        shifted[:, 2] += dz
        sk = _pack_voxel_keys(shifted)
        idx = np.searchsorted(uniq_keys, sk)
        valid = idx < num_u
        matched = np.zeros(num_u, dtype=bool)
        matched[valid] = uniq_keys[idx[valid]] == sk[valid]
        hood[matched] += uniq_counts[idx[matched]]

    return hood[inv] >= int(min_neighbors)


def _near_solid_surface(
    pos: np.ndarray, solid_tuple: tuple[np.ndarray, np.ndarray, float] | None
) -> np.ndarray:
    """Boolean mask True for positions within 1 voxel of a solid TSDF/collision voxel."""
    n = len(pos)
    if n == 0 or solid_tuple is None:
        return np.zeros((n,), dtype=bool)
    grid, origin, voxel_m = solid_tuple
    nx, ny, nz = grid.shape
    ijk = np.floor((pos - origin) / float(voxel_m)).astype(np.int32)
    inside = (
        (ijk[:, 0] >= 0)
        & (ijk[:, 0] < nx)
        & (ijk[:, 1] >= 0)
        & (ijk[:, 1] < ny)
        & (ijk[:, 2] >= 0)
        & (ijk[:, 2] < nz)
    )
    near = np.zeros((n,), dtype=bool)
    if not inside.any():
        return near
    sub = ijk[inside]
    hit = grid[sub[:, 0], sub[:, 1], sub[:, 2]] > 0
    for dx, dy, dz in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
        ci = np.clip(sub[:, 0] + dx, 0, nx - 1)
        cj = np.clip(sub[:, 1] + dy, 0, ny - 1)
        ck = np.clip(sub[:, 2] + dz, 0, nz - 1)
        hit |= grid[ci, cj, ck] > 0
    near[inside] = hit
    return near


def filter_diorama_splats(
    records: np.ndarray,
    bounds: DioramaBounds,
    *,
    solid_tuple: tuple[np.ndarray, np.ndarray, float] | None = None,
    min_opacity: float = 0.14,
    max_scale_m: float | None = None,
    keep_sky: bool = False,
    iso_cell_m: float = 0.40,
    iso_min_neighbors: int = 3,
    max_splats: int = 450_000,
) -> tuple[np.ndarray, dict[str, int]]:
    """Apply the 5-stage sky/cloud/floater filter + crisp-importance cap."""
    raw_count = int(len(records))
    counts: dict[str, int] = {
        "raw": raw_count,
        "dropped_bounds": 0,
        "dropped_opacity": 0,
        "dropped_scale": 0,
        "dropped_sky_color": 0,
        "dropped_isolated": 0,
        "dropped_cap": 0,
        "kept": 0,
    }
    if raw_count == 0:
        return records.copy(), counts

    pos = records["pos"]
    scale = records["scale"]
    rgba = records["rgba"]

    finite = np.isfinite(pos).all(axis=1) & np.isfinite(scale).all(axis=1)
    in_bounds = (
        finite
        & (pos[:, 0] >= bounds.min_x)
        & (pos[:, 0] <= bounds.max_x)
        & (pos[:, 1] >= bounds.min_y)
        & (pos[:, 1] <= bounds.max_y)
        & (pos[:, 2] >= bounds.min_z)
        & (pos[:, 2] <= bounds.max_z)
    )
    counts["dropped_bounds"] = int(raw_count - in_bounds.sum())
    cur = records[in_bounds]
    if len(cur) == 0:
        return cur, counts

    # Filter 2: Low-opacity mist / haze
    alpha = cur["rgba"][:, 3].astype(np.float32) / 255.0
    opa_ok = alpha >= float(min_opacity)
    counts["dropped_opacity"] = int(len(cur) - opa_ok.sum())
    cur = cur[opa_ok]
    if len(cur) == 0:
        return cur, counts

    # Filter 3: Giant bloated cloud/sky splats & semi-transparent overhead cloud sheets
    eff_max_scale = (
        float(max_scale_m)
        if max_scale_m is not None
        else (0.55 if bounds.is_indoor else 0.75)
    )
    max_s = cur["scale"].max(axis=1)
    alpha = cur["rgba"][:, 3].astype(np.float32) / 255.0
    overhead_sheet = (
        (max_s > 0.35)
        & (cur["pos"][:, 2] > bounds.path_p75_z + 1.0)
        & (alpha < 0.45)
    )
    scale_ok = (max_s <= eff_max_scale) & (~overhead_sheet)
    if keep_sky:
        scale_ok = max_s <= max(eff_max_scale, 5.0)
    counts["dropped_scale"] = int(len(cur) - scale_ok.sum())
    cur = cur[scale_ok]
    if len(cur) == 0:
        return cur, counts

    # Filter 4: Overhead zenith sky-blue & washed-out cloud patches (never touch ground level!)
    if not keep_sky:
        sky_gate_z = max(bounds.floor_z + 3.0, bounds.path_p75_z)
        rgb = cur["rgba"][:, :3].astype(np.float32) / 255.0
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        is_blue_sky = (b > r + 0.08) & (b > 0.42)
        c_min = np.minimum(np.minimum(r, g), b)
        c_max = np.maximum(np.maximum(r, g), b)
        is_white_cloud = (c_min > 0.78) & ((c_max - c_min) < 0.12)
        above_gate = cur["pos"][:, 2] > sky_gate_z
        if bounds.is_indoor and bounds.ceiling_z is not None:
            above_gate |= cur["pos"][:, 2] > (bounds.ceiling_z + 0.05)

        candidate_sky = above_gate & (is_blue_sky | is_white_cloud)
        if candidate_sky.any() and solid_tuple is not None:
            cand_idx = np.flatnonzero(candidate_sky)
            supported = _near_solid_surface(cur["pos"][cand_idx], solid_tuple)
            candidate_sky[cand_idx[supported]] = False
        counts["dropped_sky_color"] = int(candidate_sky.sum())
        cur = cur[~candidate_sky]
        if len(cur) == 0:
            return cur, counts

    # Filter 5: Isolated floating air specks (3x3x3 density neighborhood)
    if iso_min_neighbors > 1 and iso_cell_m > 0.0:
        iso_ok = _filter_isolated_floaters(
            cur["pos"], cell_m=iso_cell_m, min_neighbors=iso_min_neighbors
        )
        counts["dropped_isolated"] = int(len(cur) - iso_ok.sum())
        cur = cur[iso_ok]
        if len(cur) == 0:
            return cur, counts

    # Filter 6: Crisp-surface importance cap (favor opaque small/medium splats over huge blobs)
    if max_splats > 0 and len(cur) > max_splats:
        alpha = cur["rgba"][:, 3].astype(np.float32) / 255.0
        max_s = np.maximum(cur["scale"].max(axis=1).astype(np.float32), 0.0)
        score = alpha / (1.0 + max_s)
        # argpartition is O(N) vs full O(N log N) sort for 1M+ splats
        top_idx = np.argpartition(-score, max_splats)[:max_splats]
        # Order kept splats descending by importance for progressive visual clarity
        top_idx = top_idx[np.argsort(-score[top_idx], kind="mergesort")]
        counts["dropped_cap"] = int(len(cur) - max_splats)
        cur = cur[top_idx]
    else:
        alpha = cur["rgba"][:, 3].astype(np.float32) / 255.0
        max_s = np.maximum(cur["scale"].max(axis=1).astype(np.float32), 0.0)
        score = alpha / (1.0 + max_s)
        cur = cur[np.argsort(-score, kind="mergesort")]

    counts["kept"] = int(len(cur))
    return np.ascontiguousarray(cur, dtype=SPLAT_DTYPE), counts


def _records_align_with_path(records: np.ndarray, path_xyz: np.ndarray) -> bool:
    """Detect stale/unaligned ``scene.splat`` (e.g. normalized [-1,1] exports) vs ENU ``path.json``."""
    if len(records) == 0 or len(path_xyz) < 2:
        return True
    p_min = path_xyz.min(axis=0)
    p_max = path_xyz.max(axis=0)
    p_span_xy = float(np.max(p_max[:2] - p_min[:2]))
    if p_span_xy < 2.0:
        return True
    pos = records["pos"]
    finite = np.isfinite(pos).all(axis=1)
    if not finite.any():
        return False
    pos_f = pos[finite]
    s_p5, s_p95 = np.percentile(pos_f[:, :2], [5, 95], axis=0)
    s_span_xy = float(np.max(s_p95 - s_p5))
    # Reject obviously wrong scale (e.g. normalized [-1, 1] vs 40 m ENU flight path)
    if s_span_xy < p_span_xy * 0.25:
        return False
    # Require XY bounding boxes to overlap
    overlap_x = (s_p95[0] >= p_min[0] - 5.0) and (s_p5[0] <= p_max[0] + 5.0)
    overlap_y = (s_p95[1] >= p_min[1] - 5.0) and (s_p5[1] <= p_max[1] + 5.0)
    return bool(overlap_x and overlap_y)


def write_diorama_artifacts(
    run_dir: Path | str,
    out_dir: Path | str | None = None,
    *,
    source_path: Path | str | None = None,
    min_opacity: float = 0.14,
    max_scale_m: float | None = None,
    margin_xy_m: float = 6.0,
    max_splats: int = 450_000,
    keep_sky: bool = False,
) -> tuple[Path, Path, dict[str, Any]]:
    """Build and atomically write ``diorama.splat`` and ``diorama_meta.json``."""
    rdir = Path(run_dir).resolve()
    odir = Path(out_dir).resolve() if out_dir is not None else rdir
    path_xyz = _load_path_xyz(rdir)

    if source_path is not None:
        src = Path(source_path).resolve()
        if src.suffix.lower() == ".splat":
            records = read_splat_records(src)
        elif src.suffix.lower() == ".ply":
            records = read_ply_as_splat_records(src)
        else:
            raise ValueError(f"Unsupported diorama source format: {src.suffix!r}")
    elif (rdir / "scene.splat").is_file():
        src = rdir / "scene.splat"
        records = read_splat_records(src)
        # Some legacy Spirula runs store an unaligned [-1,1] scene.splat beside an aligned ENU splat.ply.
        if (rdir / "splat.ply").is_file() and not _records_align_with_path(records, path_xyz):
            src = rdir / "splat.ply"
            records = read_ply_as_splat_records(src)
    elif (rdir / "splat.ply").is_file():
        src = rdir / "splat.ply"
        records = read_ply_as_splat_records(src)
    else:
        raise FileNotFoundError(f"Neither scene.splat nor splat.ply found in {rdir}")

    collision_meta = _load_optional_json(rdir / "collision_meta.json")
    tactical_map = _load_optional_json(rdir / "tactical_map.json")
    solid_tuple = _load_optional_solid_grid(rdir, collision_meta)

    bounds = compute_diorama_bounds(
        path_xyz,
        collision_meta,
        tactical_map,
        solid_tuple,
        margin_xy_m=margin_xy_m,
    )

    kept, counts = filter_diorama_splats(
        records,
        bounds,
        solid_tuple=solid_tuple,
        min_opacity=min_opacity,
        max_scale_m=max_scale_m,
        keep_sky=keep_sky,
        max_splats=max_splats,
    )

    eff_max_scale = (
        float(max_scale_m)
        if max_scale_m is not None
        else (0.55 if bounds.is_indoor else 0.75)
    )
    splat_out = _atomic_write_bytes(odir / DIORAMA_SPLAT_FILE, kept.tobytes())
    meta: dict[str, Any] = {
        "version": DIORAMA_META_VERSION,
        "source_file": src.name,
        "is_indoor": bounds.is_indoor,
        "floor_z": round(bounds.floor_z, 4),
        "ceiling_z": round(bounds.ceiling_z, 4) if bounds.ceiling_z is not None else None,
        "default_cut_z": round(bounds.default_cut_z, 4),
        "crop_bounds_enu": bounds.to_crop_dict(),
        "size_bytes": int(splat_out.stat().st_size),
        "counts": counts,
        "params": {
            "min_opacity": float(min_opacity),
            "max_scale_m": eff_max_scale,
            "margin_xy_m": float(margin_xy_m),
            "max_splats": int(max_splats),
            "keep_sky": bool(keep_sky),
        },
    }
    meta_out = _atomic_write_json(odir / DIORAMA_META_FILE, meta)
    return splat_out, meta_out, meta
