"""Unit tests for M4.10 CPU sky/cloud-stripped diorama .splat extractor."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from d2m.collision.diorama_splat import (
    DIORAMA_META_FILE,
    DIORAMA_SPLAT_FILE,
    SPLAT_DTYPE,
    compute_diorama_bounds,
    filter_diorama_splats,
    read_ply_as_splat_records,
    read_splat_records,
    write_diorama_artifacts,
)
from d2m.collision.voxel_grid import encode_collision_grid


def _make_splats(
    pos: list[tuple[float, float, float]],
    scale: list[tuple[float, float, float]],
    rgba: list[tuple[int, int, int, int]],
) -> np.ndarray:
    arr = np.empty(len(pos), dtype=SPLAT_DTYPE)
    arr["pos"] = np.asarray(pos, dtype="<f4")
    arr["scale"] = np.asarray(scale, dtype="<f4")
    arr["rgba"] = np.asarray(rgba, dtype=np.uint8)
    arr["rot"] = np.array([[255, 128, 128, 128]] * len(pos), dtype=np.uint8)
    return arr


def _write_test_ply(path: Path, n: int = 4) -> None:
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "property float opacity\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "end_header\n"
    ).encode("ascii")
    rows = []
    for i in range(n):
        rows.append(
            struct.pack(
                "<14f",
                float(i) * 0.1, 0.0, 0.5,
                -3.0, -3.0, -3.0,  # exp(-3) ~ 0.05m
                1.0, 0.0, 0.0, 0.0,
                2.0,  # sigmoid(2) ~ 0.88
                0.0, 0.0, 0.0,  # mid-grey RGB ~ 128
            )
        )
    path.write_bytes(header + b"".join(rows))


def test_filter_removes_sky_clouds_haze_oversized_and_floaters() -> None:
    # Dense cluster of ground-level brick/asphalt splats (plus a blue car at floor level!)
    pos = [
        (0.0, 0.0, 0.5),
        (0.1, 0.0, 0.5),
        (0.0, 0.1, 0.5),
        (0.1, 0.1, 0.5),
        # Blue car near ground level MUST be preserved (below sky_gate_z!)
        (1.0, 0.0, 0.6),
        (1.1, 0.0, 0.6),
        (1.0, 0.1, 0.6),
        # Far-field sky dome (outside bounds)
        (120.0, 0.0, 20.0),
        # Low-opacity haze inside bounds
        (0.2, 0.2, 1.0),
        # Giant bloated cloud splat inside bounds
        (0.5, 0.5, 2.0),
        # Blue sky patch high overhead inside XY bounds
        (0.5, 0.5, 4.5),
        (0.6, 0.5, 4.5),
        (0.5, 0.6, 4.5),
        # White cloud patch high overhead inside XY bounds
        (1.5, 0.5, 4.8),
        (1.6, 0.5, 4.8),
        (1.5, 0.6, 4.8),
        # Isolated floating air speck (only 1 splat in cell hood)
        (3.5, 3.5, 2.5),
    ]
    scale = [(0.06, 0.06, 0.06)] * len(pos)
    scale[9] = (2.2, 2.2, 0.8)  # giant cloud blob
    rgba = [
        (160, 120, 90, 240),
        (160, 120, 90, 240),
        (160, 120, 90, 240),
        (160, 120, 90, 240),
        (40, 90, 210, 240),  # blue car at z=0.6
        (40, 90, 210, 240),
        (40, 90, 210, 240),
        (120, 180, 250, 255),  # far sky
        (200, 200, 200, 20),  # low opacity haze (~0.078)
        (230, 230, 230, 200),  # giant blob
        (110, 175, 245, 230),  # overhead blue sky
        (110, 175, 245, 230),
        (110, 175, 245, 230),
        (240, 242, 244, 230),  # overhead white cloud
        (240, 242, 244, 230),
        (240, 242, 244, 230),
        (150, 140, 130, 220),  # isolated speck
    ]
    records = _make_splats(pos, scale, rgba)
    path_xyz = np.array([[0.0, 0.0, 1.5], [2.0, 1.0, 2.0]], dtype=np.float32)
    bounds = compute_diorama_bounds(path_xyz, margin_xy_m=5.0, outdoor_headroom_m=4.0)

    kept, counts = filter_diorama_splats(records, bounds, min_opacity=0.14, keep_sky=False)
    assert counts["raw"] == len(pos)
    assert counts["dropped_bounds"] == 1
    assert counts["dropped_opacity"] == 1
    assert counts["dropped_scale"] == 1
    assert counts["dropped_sky_color"] == 6
    assert counts["dropped_isolated"] == 1
    assert counts["kept"] == 7
    assert len(kept) == 7
    # Confirm blue car at z=0.6 survived!
    assert int((kept["rgba"][:, 2] == 210).sum()) == 3


def test_solid_voxel_support_protects_overhead_white_roof_edge() -> None:
    # Overhead white splat backed by a solid TSDF voxel must survive sky-color stripping
    pos = [(0.5, 0.5, 4.5), (0.6, 0.5, 4.5), (0.5, 0.6, 4.5)]
    scale = [(0.05, 0.05, 0.05)] * 3
    rgba = [(240, 240, 240, 240)] * 3
    records = _make_splats(pos, scale, rgba)

    grid = np.zeros((10, 10, 12), dtype=np.uint8)
    # Place solid voxel at (0.5, 0.5, 4.5) with origin (0,0,0), voxel_m=0.5 -> (1, 1, 9)
    grid[1, 1, 9] = 1
    solid_tuple = (grid, np.array([0.0, 0.0, 0.0], dtype=np.float32), 0.5)
    path_xyz = np.array([[0.5, 0.5, 1.5], [1.0, 1.0, 2.0]], dtype=np.float32)
    bounds = compute_diorama_bounds(path_xyz, solid_tuple=solid_tuple, margin_xy_m=4.0)
    kept, counts = filter_diorama_splats(records, bounds, solid_tuple=solid_tuple, keep_sky=False)
    assert counts["dropped_sky_color"] == 0
    assert counts["kept"] == 3
    assert len(kept) == 3


def test_cap_prefers_crisp_small_splats_over_blurry_large_ones() -> None:
    pos = [(0.0, 0.0, 0.5), (0.05, 0.0, 0.5), (0.1, 0.0, 0.5), (0.15, 0.0, 0.5)]
    scale = [
        (0.50, 0.50, 0.50),  # blurry large splat
        (0.03, 0.03, 0.03),  # crisp small splat
        (0.04, 0.04, 0.04),  # crisp small splat
        (0.45, 0.45, 0.45),  # blurry large splat
    ]
    rgba = [(120, 120, 120, 240)] * 4
    records = _make_splats(pos, scale, rgba)
    path_xyz = np.array([[0.0, 0.0, 1.5]], dtype=np.float32)
    bounds = compute_diorama_bounds(path_xyz, margin_xy_m=4.0)

    kept, counts = filter_diorama_splats(
        records, bounds, max_splats=2, iso_min_neighbors=1, keep_sky=True
    )
    assert counts["dropped_cap"] == 2
    assert len(kept) == 2
    assert float(kept["scale"].max()) < 0.05


def test_write_artifacts_prefers_splat_and_falls_back_to_ply(tmp_path: Path) -> None:
    # 1. PLY fallback (like spirula_0006_full)
    ply_dir = tmp_path / "ply_only"
    ply_dir.mkdir()
    _write_test_ply(ply_dir / "splat.ply", n=4)
    (ply_dir / "path.json").write_text(
        json.dumps({"frames": [{"pos": [0.0, 0.0, 1.2]}, {"pos": [0.5, 0.0, 1.2]}]}),
        encoding="utf-8",
    )
    splat_out, meta_out, meta = write_diorama_artifacts(ply_dir)
    assert splat_out.name == DIORAMA_SPLAT_FILE
    assert meta_out.name == DIORAMA_META_FILE
    assert meta["source_file"] == "splat.ply"
    assert meta["counts"]["kept"] == 4
    loaded = read_splat_records(splat_out)
    assert len(loaded) == 4
    assert np.all(np.isfinite(loaded["pos"]))

    # 2. Scene.splat preferred when both exist
    both_dir = tmp_path / "both"
    both_dir.mkdir()
    _write_test_ply(both_dir / "splat.ply", n=2)
    recs = _make_splats(
        [(0.0, 0.0, 0.5), (0.05, 0.0, 0.5), (0.1, 0.0, 0.5)],
        [(0.05, 0.05, 0.05)] * 3,
        [(150, 140, 120, 230)] * 3,
    )
    (both_dir / "scene.splat").write_bytes(recs.tobytes())
    (both_dir / "path.json").write_text(
        json.dumps({"frames": [{"pos": [0.0, 0.0, 1.2]}]}),
        encoding="utf-8",
    )
    grid = np.zeros((4, 4, 4), dtype=np.uint8)
    grid_bytes, grid_meta = encode_collision_grid(
        grid, np.array([-1.0, -1.0, 0.0], dtype=np.float32), 0.5
    )
    (both_dir / "collision_meta.json").write_text(json.dumps(grid_meta), encoding="utf-8")
    (both_dir / "collision_grid.bin").write_bytes(grid_bytes)
    _, _, meta2 = write_diorama_artifacts(both_dir)
    assert meta2["source_file"] == "scene.splat"
    assert meta2["counts"]["kept"] == 3


def test_read_ply_empty_and_invalid_splat_size(tmp_path: Path) -> None:
    empty_ply = tmp_path / "empty.ply"
    _write_test_ply(empty_ply, n=0)
    assert len(read_ply_as_splat_records(empty_ply)) == 0

    bad = tmp_path / "bad.splat"
    bad.write_bytes(b"12345")
    with pytest.raises(ValueError, match="multiple of 32"):
        read_splat_records(bad)


def test_falls_back_to_ply_when_scene_splat_is_unaligned(tmp_path: Path) -> None:
    run_dir = tmp_path / "unaligned_splat"
    run_dir.mkdir()
    # Normalized [-1, 1] legacy scene.splat vs 40 m ENU path.json
    tiny = _make_splats(
        [(-0.5, -0.5, 0.0), (0.0, 0.0, 0.0), (0.5, 0.5, 0.0)],
        [(0.05, 0.05, 0.05)] * 3,
        [(180, 180, 180, 240)] * 3,
    )
    (run_dir / "scene.splat").write_bytes(tiny.tobytes())
    _write_test_ply(run_dir / "splat.ply", n=4)
    (run_dir / "path.json").write_text(
        json.dumps({"frames": [{"pos": [0.0, 0.0, 1.5]}, {"pos": [40.0, 20.0, 3.0]}]}),
        encoding="utf-8",
    )
    _, _, meta = write_diorama_artifacts(run_dir)
    assert meta["source_file"] == "splat.ply"
    assert meta["counts"]["kept"] == 4
