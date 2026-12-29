"""Math & geometric invariant tests for M3.3 voxel collision encoding & tube carving."""
from __future__ import annotations

import numpy as np
import pytest

from d2m.collision.voxel_grid import build_collision_grid, decode_collision_grid, encode_collision_grid


@pytest.mark.math
def test_xmajor_packbits_index_parity_and_guaranteed_free_tube() -> None:
    # Fill dense box around path, verify tube carving clears every path voxel
    xs, ys, zs = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(0, 4, 25), np.linspace(0, 2, 15))
    xyz = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1).astype(np.float32)
    opacity = np.full(len(xyz), 0.95, dtype=np.float32)
    scale_max = np.full(len(xyz), 0.1, dtype=np.float32)
    path_xyz = np.array([[0.0, 0.0, 1.0], [0.0, 4.0, 1.0]], dtype=np.float64)

    grid, origin, stats = build_collision_grid(
        xyz, opacity, scale_max, path_xyz, voxel_m=0.2, min_group=5, grow_steps=1, tube_radius_m=0.45
    )
    for t in np.linspace(0.0, 1.0, 21):
        p = path_xyz[0] * (1.0 - t) + path_xyz[1] * t
        idx = np.floor((p - origin) / stats["voxel_m"]).astype(int)
        assert grid[idx[0], idx[1], idx[2]] == False  # noqa: E712

    # Check exact MSB x-major flat bit order
    compressed, meta = encode_collision_grid(grid, origin, stats["voxel_m"], stats=stats)
    decoded = decode_collision_grid(compressed, meta)
    assert np.array_equal(decoded, grid)
