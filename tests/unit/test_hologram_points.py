"""Unit tests for M4.4 pure-CPU hologram RGB point cloud extractor & D2MP codec."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from d2m.collision.hologram_points import (
    decode_hologram_points,
    encode_hologram_points,
    extract_hologram_points,
    write_hologram_points,
)


def _write_synthetic_ply(path: Path, xyz: np.ndarray, dc: np.ndarray, opacity_logit: np.ndarray) -> None:
    n = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("f_dc_0", "<f4"),
            ("f_dc_1", "<f4"),
            ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
        ]
    )
    arr = np.empty(n, dtype=dtype)
    arr["x"] = xyz[:, 0]
    arr["y"] = xyz[:, 1]
    arr["z"] = xyz[:, 2]
    arr["f_dc_0"] = dc[:, 0]
    arr["f_dc_1"] = dc[:, 1]
    arr["f_dc_2"] = dc[:, 2]
    arr["opacity"] = opacity_logit
    path.write_bytes(header + arr.tobytes())


@pytest.mark.unit
def test_hologram_points_encode_decode_roundtrip() -> None:
    xyz = np.array([[1.0, -2.5, 3.25], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.array([[255, 128, 0], [10, 20, 240]], dtype=np.uint8)
    raw = encode_hologram_points(xyz, rgb)
    assert raw[:4] == b"D2MP"
    assert len(raw) == 8 + 2 * 12 + 2 * 3

    dec_xyz, dec_rgb = decode_hologram_points(raw)
    assert np.allclose(dec_xyz, xyz, atol=1e-6)
    assert np.array_equal(dec_rgb, rgb)

    with pytest.raises(ValueError):
        decode_hologram_points(b"NOPE0000")


@pytest.mark.unit
def test_extract_and_write_hologram_points_filters_and_caps(tmp_path: Path) -> None:
    ply = tmp_path / "splat.ply"
    rng = np.random.default_rng(7)
    # 50 opaque points + 10 transparent points
    xyz = rng.uniform(-5.0, 5.0, size=(60, 3)).astype(np.float32)
    dc = rng.uniform(-2.0, 2.0, size=(60, 3)).astype(np.float32)
    opa = np.concatenate([np.full(50, 3.0), np.full(10, -4.0)]).astype(np.float32)
    _write_synthetic_ply(ply, xyz, dc, opa)

    out_xyz, out_rgb = extract_hologram_points(ply, min_opacity=0.35, voxel_m=0.05, max_points=25)
    assert len(out_xyz) == 25
    assert out_rgb.dtype == np.uint8
    assert np.isfinite(out_xyz).all()

    out_file = write_hologram_points(ply, max_points=20)
    assert out_file.name == "hologram_points.bin"
    dec_xyz, dec_rgb = decode_hologram_points(out_file.read_bytes())
    assert len(dec_xyz) == 20
    assert dec_rgb.shape == (20, 3)


@pytest.mark.unit
def test_extract_hologram_points_filters_extreme_outliers(tmp_path: Path) -> None:
    ply = tmp_path / "outliers.ply"
    xyz = np.array([[1.0, 2.0, 3.0], [1e20, 0.0, 0.0], [-1e12, 0.0, 0.0]], dtype=np.float32)
    dc = np.zeros((3, 3), dtype=np.float32)
    opa = np.full(3, 5.0, dtype=np.float32)
    _write_synthetic_ply(ply, xyz, dc, opa)

    out_xyz, _out_rgb = extract_hologram_points(ply)
    assert len(out_xyz) == 1
    assert np.allclose(out_xyz[0], [1.0, 2.0, 3.0])
