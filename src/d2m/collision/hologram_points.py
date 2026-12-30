"""Pure-CPU voxel-downsampled RGB point cloud extractor for M4.4 Hologram Overview.

Reads any engine's standard 3DGS ``splat.ply`` (zero CUDA/PyTorch/Spirula dependency),
filters low-opacity splats, voxel-downsamples to at most ``max_points`` (default 120k),
and writes a compact ``D2MP`` binary file (< 2 MB):

    Header (8 bytes): magic b"D2MP" + uint32 little-endian point count N
    Positions:        N * 3 float32 (little-endian ENU meters)
    Colors:           N * 3 uint8 RGB (0..255)
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from d2m.collision.voxel_grid import _PLY_DTYPE_MAP

HOLOGRAM_POINTS_MAGIC = b"D2MP"
HOLOGRAM_POINTS_FILE = "hologram_points.bin"
_SH_C0 = 0.28209479177387814


def _read_ply_xyz_rgb_opacity(
    ply_path: Path | str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0,), dtype=np.float32),
            )

        dtype = np.dtype([(name, _PLY_DTYPE_MAP[ptype]) for ptype, name in props])
        arr = np.fromfile(f, dtype=dtype, count=n_verts)

    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    names = set(arr.dtype.names or ())

    if "opacity" in names:
        opa_raw = arr["opacity"].astype(np.float32)
        opacity = 1.0 / (1.0 + np.exp(-np.clip(opa_raw, -20.0, 20.0)))
    else:
        opacity = np.ones((len(xyz),), dtype=np.float32)

    if {"f_dc_0", "f_dc_1", "f_dc_2"} <= names:
        dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1).astype(np.float32)
        rgb_f = np.clip(0.5 + _SH_C0 * dc, 0.0, 1.0)
        rgb = np.round(rgb_f * 255.0).astype(np.uint8)
    elif {"red", "green", "blue"} <= names:
        rgb = np.stack([arr["red"], arr["green"], arr["blue"]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 200, dtype=np.uint8)

    return xyz, rgb, opacity.astype(np.float32)


def encode_hologram_points(xyz: np.ndarray, rgb: np.ndarray) -> bytes:
    """Encode ``(xyz [N,3] float32, rgb [N,3] uint8)`` into ``D2MP`` binary bytes."""
    pts = np.ascontiguousarray(xyz, dtype="<f4")
    cols = np.ascontiguousarray(rgb, dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"xyz must have shape (N, 3), got {pts.shape}.")
    if cols.shape != pts.shape:
        raise ValueError(f"rgb must have shape {pts.shape}, got {cols.shape}.")
    count = int(pts.shape[0])
    header = HOLOGRAM_POINTS_MAGIC + struct.pack("<I", count)
    return header + pts.tobytes() + cols.tobytes()


def decode_hologram_points(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode ``D2MP`` binary bytes back into ``(xyz [N,3] float32, rgb [N,3] uint8)``."""
    if len(data) < 8 or data[:4] != HOLOGRAM_POINTS_MAGIC:
        raise ValueError("Invalid D2MP header.")
    (count,) = struct.unpack("<I", data[4:8])
    expected = 8 + count * 12 + count * 3
    if len(data) != expected:
        raise ValueError(f"Invalid D2MP byte length: expected {expected}, got {len(data)}.")
    if count == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    pos_end = 8 + count * 12
    xyz = np.frombuffer(data, dtype="<f4", count=count * 3, offset=8).reshape(count, 3).copy()
    rgb = np.frombuffer(data, dtype=np.uint8, count=count * 3, offset=pos_end).reshape(count, 3).copy()
    return xyz, rgb


def extract_hologram_points(
    ply_path: Path | str,
    *,
    min_opacity: float = 0.35,
    voxel_m: float = 0.12,
    max_points: int = 120_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a voxel-downsampled, capped RGB point cloud from a 3DGS ``.ply``."""
    xyz, rgb, opacity = _read_ply_xyz_rgb_opacity(ply_path)
    keep = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(opacity)
        & (opacity >= float(min_opacity))
        & (np.abs(xyz) < 1.0e4).all(axis=1)
    )
    xyz = xyz[keep]
    rgb = rgb[keep]
    if len(xyz) == 0:
        return xyz, rgb

    # Voxel-grid representative selection (deterministic first point per cell)
    if voxel_m > 0.0:
        keys = np.floor(xyz / float(voxel_m)).astype(np.int64)
        _, first_idx = np.unique(keys, axis=0, return_index=True)
        first_idx.sort()
        xyz = xyz[first_idx]
        rgb = rgb[first_idx]

    if len(xyz) > max_points:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(xyz), size=int(max_points), replace=False))
        xyz = xyz[sel]
        rgb = rgb[sel]

    return xyz, rgb


def write_hologram_points(
    ply_path: Path | str,
    out_path: Path | str | None = None,
    *,
    min_opacity: float = 0.35,
    voxel_m: float = 0.12,
    max_points: int = 120_000,
) -> Path:
    """Extract from ``ply_path`` and write ``hologram_points.bin``."""
    p = Path(ply_path)
    dst = Path(out_path) if out_path is not None else p.parent / HOLOGRAM_POINTS_FILE
    xyz, rgb = extract_hologram_points(
        p,
        min_opacity=min_opacity,
        voxel_m=voxel_m,
        max_points=max_points,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(encode_hologram_points(xyz, rgb))
    return dst
