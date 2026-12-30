"""Unit tests for M4.6 RANSAC structural plane separation & 2.5D OBB object extraction."""
from __future__ import annotations

import math

import numpy as np

from d2m.collision.hitboxes import HitboxItem, HitboxesFile, write_hitboxes
from d2m.collision.object_extractor import extract_object_obbs, merge_with_existing_hitboxes


def _fill_rotated_box(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_m: float,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    yaw_deg: float,
) -> None:
    cx, cy, cz = center
    sx, sy, sz = size
    ang = math.radians(yaw_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    lx = np.linspace(-sx * 0.5, sx * 0.5, max(2, int(round(sx / voxel_m)) + 1))
    ly = np.linspace(-sy * 0.5, sy * 0.5, max(2, int(round(sy / voxel_m)) + 1))
    lz = np.linspace(-sz * 0.5, sz * 0.5, max(2, int(round(sz / voxel_m)) + 1))
    xx, yy, zz = np.meshgrid(lx, ly, lz, indexing="ij")
    wx = cx + xx * ca - yy * sa
    wy = cy + xx * sa + yy * ca
    wz = cz + zz
    pts = np.stack([wx.ravel(), wy.ravel(), wz.ravel()], axis=1)
    idx = np.floor((pts - origin) / voxel_m).astype(int)
    dims = np.array(grid.shape, dtype=int)
    ok = ((idx >= 0) & (idx < dims)).all(axis=1)
    idx = idx[ok]
    grid[idx[:, 0], idx[:, 1], idx[:, 2]] = True


def test_extract_room_planes_and_rotated_obbs() -> None:
    voxel_m = 0.20
    origin = np.array([-4.0, -4.0, -0.4], dtype=np.float64)
    grid = np.zeros((42, 42, 20), dtype=bool)

    # Floor (z ≈ 0.0) and ceiling (z ≈ 3.0)
    grid[2:40, 2:40, 2] = True
    grid[2:40, 2:40, 17] = True
    # 4 enclosing walls
    grid[2, 2:40, 2:18] = True
    grid[39, 2:40, 2:18] = True
    grid[2:40, 2, 2:18] = True
    grid[2:40, 39, 2:18] = True

    # Two distinct interior objects: a 30-deg rotated table and a pillar
    _fill_rotated_box(grid, origin, voxel_m, center=(-1.0, -0.5, 0.9), size=(1.6, 0.9, 1.0), yaw_deg=30.0)
    _fill_rotated_box(grid, origin, voxel_m, center=(1.8, 1.4, 1.5), size=(0.7, 0.7, 2.0), yaw_deg=0.0)

    # 3 tiny noise specks (2 voxels each) -> must be ignored
    grid[20, 20, 10:12] = True
    grid[10, 30, 8:10] = True
    grid[30, 10, 9:11] = True

    boxes, summary = extract_object_obbs(
        grid,
        origin,
        voxel_m,
        max_planes=8,
        plane_dist_m=0.22,
        min_plane_inliers=200,
        min_voxels=12,
        seed=7,
    )

    assert summary["floor_planes"] >= 1
    assert summary["ceiling_planes"] >= 1
    assert summary["wall_planes"] >= 4
    assert len(boxes) == 2

    # Check unit quaternion norms and center accuracy (< 0.25 m)
    targets = [np.array([-1.0, -0.5, 0.9]), np.array([1.8, 1.4, 1.5])]
    for b in boxes:
        assert b.type == "obb"
        assert b.kind == "obstacle"
        qnorm = math.sqrt(sum(c * c for c in b.quat_wxyz))
        assert abs(qnorm - 1.0) < 1e-5
    for tgt in targets:
        best_err = min(float(np.linalg.norm(np.array(b.center) - tgt)) for b in boxes)
        assert best_err < 0.25


def test_merge_preserves_manual_and_nofly(tmp_path) -> None:
    existing = tmp_path / "hitboxes.json"
    manual = HitboxItem(id="manual_pillar", label="Custom", type="aabb", kind="building", center=[0, 0, 1], size=[1, 1, 2])
    nofly = HitboxItem(id="obj_nofly", label="Restricted", type="aabb", kind="nofly", center=[2, 2, 1], size=[1, 1, 2])
    old_auto = HitboxItem(id="obj_001", label="Old", type="obb", kind="obstacle", center=[5, 5, 1], size=[1, 1, 1])
    write_hitboxes(HitboxesFile(boxes=[manual, nofly, old_auto]), existing)

    new_auto = [HitboxItem(id="obj_001", label="Chair", type="obb", kind="obstacle", center=[1, 1, 0.5], size=[0.6, 0.6, 0.9])]
    merged = merge_with_existing_hitboxes(new_auto, existing)
    ids = [b.id for b in merged.boxes]
    assert "manual_pillar" in ids
    assert "obj_nofly" in ids
    assert "obj_001" in ids
    assert [b for b in merged.boxes if b.id == "obj_001"][0].label == "Chair"
