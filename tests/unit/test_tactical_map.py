"""Unit & synthetic multi-floor tests for M4.9 semantic tactical minimap generator."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from d2m.collision.tactical_map import (
    SemanticHit3D,
    build_floor_tactical_layer,
    build_tactical_map,
    detect_floors,
    project_semantic_hits_to_map,
    render_tactical_preview_png,
    write_tactical_map,
)
from d2m.collision.voxel_grid import encode_collision_grid


def _build_synthetic_two_story_grid() -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """2-floor scene: F1 (indoor room + doorway + pillar + outdoor yard + desk/chair/person) and F2."""
    vm = 0.25
    origin = np.array([-8.0, -8.0, 0.0], dtype=np.float64)
    grid = np.zeros((64, 64, 28), dtype=bool)

    # F1 floor at z ≈ 0.0 (k=0), ceiling / F2 floor at z ≈ 3.0 (k=12), F2 ceiling at z ≈ 6.0 (k=24)
    # Indoor building occupies x in [0..32), y in [8..40)
    grid[0:32, 8:40, 0] = True
    grid[0:32, 8:40, 12] = True
    grid[0:32, 8:40, 24] = True
    # Outdoor ground in x in [32..60), y in [8..56) — NO ceiling above it!
    grid[32:60, 8:56, 0] = True

    # F1 walls around indoor room (k=1..11) with doorway gap on East wall (x=31, y=22..25 => 1.0 m wide!)
    grid[1, 8:40, 1:12] = True
    grid[31, 8:22, 1:12] = True
    grid[31, 26:40, 1:12] = True  # 4-voxel = 1.0 m doorway opening at j=22..25
    grid[1:32, 8, 1:12] = True
    grid[1:32, 39, 1:12] = True

    # F2 walls (k=13..23)
    grid[1, 8:40, 13:24] = True
    grid[31, 8:40, 13:24] = True
    grid[1:32, 8, 13:24] = True
    grid[1:32, 39, 13:24] = True

    # Tall circular column / pole outdoors at (44, 24), height > 2.0 m (k=1..10)
    grid[43:46, 23:26, 1:10] = True

    # Low desk/chair cluster indoors (ONLY k=1..4 => 1.0 m tall, cut cleanly below head-height slice!)
    grid[10:15, 16:20, 1:4] = True

    # Tall clutter blob (standing person / tall chair) at (18, 22) reaching head height (k=1..8)
    grid[18:20, 22:24, 1:8] = True

    path = np.array(
        [
            [-4.0, -2.0, 1.4],
            [-1.0, -2.0, 1.4],
            [2.0, -2.0, 1.4],
            [-4.0, -2.0, 4.4],
            [-2.0, 0.0, 4.4],
        ],
        dtype=np.float64,
    )
    return grid, origin, vm, path


def test_detects_two_floors_indoor_outdoor_doors_and_poles() -> None:
    grid, origin, vm, path = _build_synthetic_two_story_grid()
    floors = detect_floors(grid, origin, vm, path)
    assert len(floors) == 2
    assert floors[0][0] < 1.0
    assert 2.5 <= floors[1][0] <= 3.6

    f1 = build_floor_tactical_layer(0, floors[0][0], floors[0][1], grid, origin, vm, path)
    assert len(f1["indoor_polys"]) >= 1
    assert len(f1["seen_polys"]) >= 1
    assert len(f1["wall_polys"]) >= 1
    assert len(f1["poles"]) >= 1
    # Verify circular pole is near world (3.1, -1.9)
    best_pole = min(math.hypot(p["x"] - 3.125, p["y"] - (-1.875)) for p in f1["poles"])
    assert best_pole < 0.75
    # Verify doorway opening detected on East wall around x = -0.125, y = -2.0
    assert len(f1["doors"]) >= 1
    assert any(0.65 <= d["width_m"] <= 1.45 for d in f1["doors"])


def test_semantic_layer_keeps_cars_trees_poles_and_suppresses_furniture_and_people() -> None:
    grid, origin, vm, path = _build_synthetic_two_story_grid()
    # Add isolated clutter blob at head height matching a chair/person
    wall_slice = np.zeros((64, 64), dtype=bool)
    wall_slice[20:23, 20:23] = True  # small clutter blob to suppress
    wall_slice[5:40, 5:7] = True     # giant architectural wall (must NEVER be suppressed!)

    hits = [
        SemanticHit3D(label="person", score=0.78, pos_enu=(-2.6, -2.6, 1.5), est_radius_m=0.5),
        SemanticHit3D(label="chair", score=0.65, pos_enu=(-2.6, -2.6, 1.5), est_radius_m=0.5),
        SemanticHit3D(label="desk", score=0.80, pos_enu=(-6.5, -6.5, 1.5), est_radius_m=0.6),  # over giant wall
        SemanticHit3D(label="car", score=0.85, pos_enu=(4.0, 2.0, 1.0), est_radius_m=1.2),
        SemanticHit3D(label="tree", score=0.72, pos_enu=(5.5, -3.5, 1.5), est_radius_m=0.9),
        SemanticHit3D(label="pole", score=0.68, pos_enu=(2.0, 4.0, 1.5), est_radius_m=0.25),
    ]

    out = project_semantic_hits_to_map(hits, floor_z=0.0, ceil_z=2.9, wall_slice=wall_slice, origin_xy=origin[:2], voxel_m=vm)
    assert out["suppressed_cells"] == 9
    assert not out["cleaned_slice"][21, 21]  # person/chair erased!
    assert out["cleaned_slice"][10, 6]       # giant wall untouched!
    assert len(out["cars"]) == 1
    assert len(out["trees"]) == 1
    assert len(out["poles"]) == 1
    assert 0.45 <= out["trees"][0]["r"] <= 2.2
    assert 0.16 <= out["poles"][0]["r"] <= 0.45


def test_build_tactical_map_and_preview_png(tmp_path: Path) -> None:
    grid, origin, vm, path = _build_synthetic_two_story_grid()
    blob, meta = encode_collision_grid(grid, origin, vm, stats={"solid_voxels": int(grid.sum())})
    (tmp_path / "collision_grid.bin").write_bytes(blob)
    (tmp_path / "collision_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "path.json").write_text(
        json.dumps({"frames": [{"pos": p.tolist()} for p in path]}),
        encoding="utf-8",
    )

    tmap = build_tactical_map(tmp_path, semantic_ai=False)
    assert tmap["palette"] == "teal_charcoal_white_v1"
    assert len(tmap["floors"]) == 2
    out_json = write_tactical_map(tmap, tmp_path / "tactical_map.json")
    assert out_json.is_file()
    out_png = render_tactical_preview_png(tmap, 0, tmp_path / "preview_f1.png", size_px=512)
    assert out_png.is_file() and out_png.stat().st_size > 1000
