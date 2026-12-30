"""Unit tests for M3.3 voxel collision builder, hitboxes.json & CLI."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from d2m.collision.cli import main as collision_cli_main
from d2m.collision.hitboxes import HitboxesFile, HitboxItem, load_hitboxes, write_hitboxes
from d2m.collision.voxel_grid import (
    build_collision_grid,
    decode_collision_grid,
    encode_collision_grid,
)


@pytest.mark.unit
def test_hitboxes_schema_and_roundtrip(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        HitboxItem(id="b1", center=[0, 0, 0], size=[-1, 2, 3])
    with pytest.raises(ValidationError):
        HitboxItem(id="b2", center=[0, 0, 0], size=[1, 2, 3], quat_wxyz=[2, 0, 0, 0])

    hb = HitboxesFile(
        boxes=[
            HitboxItem(id="wall_1", label="North Wall", type="aabb", kind="building", center=[0, 5, 2], size=[10, 0.5, 4]),
            HitboxItem(
                id="pillar_1",
                label="Column",
                type="obb",
                kind="obstacle",
                center=[2, 2, 1.5],
                size=[0.8, 0.8, 3.0],
                quat_wxyz=[0.9238795, 0, 0, 0.3826834],
            ),
        ]
    )
    out = tmp_path / "hitboxes.json"
    write_hitboxes(hb, out)
    loaded = load_hitboxes(out)
    assert len(loaded.boxes) == 2
    assert loaded.boxes[0].id == "wall_1"


@pytest.mark.unit
def test_build_collision_grid_prunes_floaters_and_carves_path() -> None:
    # Floor at z=0, wall at y=4, plus a tiny 3-point floater at (0, 1, 2)
    xs, ys = np.meshgrid(np.linspace(-2, 2, 25), np.linspace(-2, 5, 35))
    floor = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    wx, wz = np.meshgrid(np.linspace(-2, 2, 25), np.linspace(0, 3, 20))
    wall = np.stack([wx.ravel(), np.full(wx.size, 4.0), wz.ravel()], axis=1)
    floater = np.array([[0.0, 1.0, 2.0], [0.05, 1.0, 2.0]])
    xyz = np.concatenate([floor, wall, floater], axis=0).astype(np.float32)
    opacity = np.full(len(xyz), 0.9, dtype=np.float32)
    scale_max = np.full(len(xyz), 0.1, dtype=np.float32)
    path_xyz = np.array([[0.0, -1.0, 1.5], [0.0, 2.0, 1.5]], dtype=np.float64)

    grid, origin, stats = build_collision_grid(
        xyz, opacity, scale_max, path_xyz, voxel_m=0.25, min_group=10, grow_steps=1, tube_radius_m=0.5
    )
    assert stats["solid_voxels"] > 0
    assert stats["path_blocked_pct"] == 0.0

    # Floater voxel must be pruned
    fi = tuple(np.floor((np.array([0.0, 1.0, 2.0]) - origin) / stats["voxel_m"]).astype(int))
    assert grid[fi] == False  # noqa: E712


@pytest.mark.unit
def test_encode_decode_collision_grid_roundtrip() -> None:
    rng = np.random.default_rng(7)
    grid = rng.random((13, 17, 11)) > 0.72
    origin = np.array([-3.2, 1.5, -0.4])
    compressed, meta = encode_collision_grid(grid, origin, 0.2)
    decoded = decode_collision_grid(compressed, meta)
    assert decoded.shape == grid.shape
    assert np.array_equal(decoded, grid)


@pytest.mark.unit
def test_cli_build_on_synthetic_ply(tmp_path: Path) -> None:
    import torch

    from d2m.gs.export import export_ply
    from d2m.gs.init_points import GaussianModel, rgb_to_sh0

    run_dir = tmp_path / "run_col"
    run_dir.mkdir(parents=True)
    n = 120
    means = torch.randn(n, 3) * 0.5 + torch.tensor([0.0, 4.0, 1.0])
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    scales_log = torch.full((n, 3), -2.2)
    opacities_logit = torch.full((n,), 2.5)
    sh0 = rgb_to_sh0(torch.rand(n, 3))
    shN = torch.zeros(n, 15, 3)
    export_ply(GaussianModel(means, quats, scales_log, opacities_logit, sh0, shN, sh_degree=3), run_dir / "splat.ply")
    (run_dir / "path.json").write_text(
        json.dumps({"frames": [{"frame_idx": 1, "t_s": 0.0, "pos": [0.0, 0.0, 1.5], "quat_wxyz": [1, 0, 0, 0]}]}),
        encoding="utf-8",
    )
    rc = collision_cli_main(["build", str(run_dir), "--min-group", "5"])
    assert rc == 0
    assert (run_dir / "collision_meta.json").is_file()
    assert (run_dir / "collision_grid.bin").is_file()
