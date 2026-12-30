"""Unit tests for M4.6 multi-view depth-spread & grazing-angle consensus collision builder."""
from __future__ import annotations

import math

import numpy as np
import torch

from d2m.collision.depth_consensus import (
    ConsensusConfig,
    _carve_rays_into_free_counts,
    _strip_stray_spikes,
    build_cpu_sor_collision_grid,
    compute_depth_normals_and_cos_incidence,
    fuse_multiview_votes,
    subsample_path_stops,
)


def test_depth_normals_reject_grazing_angles() -> None:
    h, w = 32, 32
    xs = torch.linspace(-1.0, 1.0, w)
    ys = torch.linspace(-1.0, 1.0, h)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    # Fronto-parallel plane at z = 3.0 m
    fronto = torch.stack([xx, yy, torch.full_like(xx, 3.0)], dim=-1)
    cos_fronto = compute_depth_normals_and_cos_incidence(fronto)
    assert float(cos_fronto[h // 2, w // 2]) > 0.99
    # 1-pixel border is always rejected (0.0)
    assert float(cos_fronto[0, w // 2]) == 0.0

    # Steeply slanted ~80 degree plane (z = 2.0 + tan(80°) * x)
    slope = math.tan(math.radians(80.0))
    grazing = torch.stack([xx, yy, 2.5 + slope * xx], dim=-1)
    cos_grazing = compute_depth_normals_and_cos_incidence(grazing)
    thresh = math.cos(math.radians(68.0))
    interior = cos_grazing[4:-4, 4:-4]
    assert float(interior.mean()) < thresh


def test_multiview_voting_and_ray_carving() -> None:
    dims = (20, 20, 10)
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    voxel_m = 0.25

    hit_counts = np.zeros(dims, dtype=np.uint16)
    free_counts = np.zeros(dims, dtype=np.uint16)

    # Single-view floater at (5, 5, 5) -> must be rejected (< 3 views)
    hit_counts[5, 5, 5] = 1
    # Mid-air floater at (6, 5, 5) seen by 3 stops, BUT carved free 8 times
    hit_counts[6, 5, 5] = 3
    free_counts[6, 5, 5] = 8
    # Real wall at (14, 5, 5) seen by 4 stops, carved 0 times -> survives
    hit_counts[14, 5, 5] = 4

    fused = fuse_multiview_votes(hit_counts, free_counts, min_views=3)
    assert not fused[5, 5, 5]
    assert not fused[6, 5, 5]
    assert fused[14, 5, 5]

    # Verify ray carving clears interior voxels between stop and hit
    fc = np.zeros(dims, dtype=np.uint16)
    stop = np.array([0.5, 1.375, 1.375])
    endpoint = np.array([4.0, 1.375, 1.375])
    _carve_rays_into_free_counts(fc, origin, voxel_m, stop, endpoint[None, :], max_rays=16)
    assert fc[6, 5, 5] == 1  # max +1 per stop per voxel
    assert fc[15, 5, 5] == 0  # endpoint itself is not carved


def test_strip_stray_spikes_keeps_flat_thin_wall() -> None:
    grid = np.zeros((10, 10, 10), dtype=bool)
    # 1-voxel-thick vertical wall in YZ plane
    grid[5, 2:8, 2:8] = True
    # Single isolated stray voxel
    grid[1, 1, 1] = True
    cleaned = _strip_stray_spikes(grid, min_26_neighbors=3)
    assert not cleaned[1, 1, 1]
    assert cleaned[5, 5, 5]


def test_subsample_path_stops_spacing() -> None:
    t = np.linspace(0.0, 10.0, 101)
    path = np.stack([t, np.zeros_like(t), np.full_like(t, 1.5)], axis=1)
    stops = subsample_path_stops(path, spacing_m=1.0)
    assert 9 <= len(stops) <= 13
    assert np.allclose(stops[0], path[0])


def test_cpu_sor_removes_midair_outliers() -> None:
    rng = np.random.default_rng(123)
    # Solid wall at x = 3.0 m (dense sheet)
    yy, zz = np.meshgrid(np.linspace(-2.0, 2.0, 25), np.linspace(0.0, 2.5, 16))
    wall = np.stack([np.full(yy.size, 3.0), yy.ravel(), zz.ravel()], axis=1)
    # Floor at z = 0.0 m
    fx, fy = np.meshgrid(np.linspace(-2.0, 3.0, 25), np.linspace(-2.0, 2.0, 21))
    floor = np.stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)], axis=1)
    # Sparse random floating outliers in mid-air
    outliers = rng.uniform(low=[-1.5, -1.5, 1.0], high=[2.2, 1.5, 2.2], size=(25, 3))

    xyz = np.concatenate([wall, floor, outliers], axis=0).astype(np.float32)
    opacity = np.full(len(xyz), 0.9, dtype=np.float32)
    scale_max = np.full(len(xyz), 0.1, dtype=np.float32)
    path = np.array([[0.0, 0.0, 1.3], [0.5, 0.0, 1.3], [1.0, 0.0, 1.3]], dtype=np.float64)

    cfg = ConsensusConfig(voxel_m=0.20, min_group=10, margin_m=2.0)
    grid, origin, stats = build_cpu_sor_collision_grid(xyz, opacity, scale_max, path, config=cfg)
    assert stats["mode"] == "consensus_cpu_sor"
    assert stats["solid_voxels"] > 0
    assert stats["discarded_noise_pct"] > 0.0

    # Check wall survives at x = 3.0, y = 0.0, z = 1.2
    wi, wj, wk = np.floor((np.array([3.0, 0.0, 1.2]) - origin) / cfg.voxel_m).astype(int)
    assert grid[wi - 1 : wi + 2, wj, wk].any()

    # Check flight path position is strictly free
    pi, pj, pk = np.floor((np.array([0.5, 0.0, 1.3]) - origin) / cfg.voxel_m).astype(int)
    assert not grid[pi, pj, pk]
