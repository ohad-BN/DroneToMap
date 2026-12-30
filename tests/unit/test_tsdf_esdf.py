"""Unit & geometric-invariant tests for M4.7 TSDF fusion, ESDF quantization & Surface Nets."""
from __future__ import annotations

import numpy as np

from d2m.collision.tsdf_esdf import (
    TsdfConfig,
    build_tsdf_cpu_fallback,
    compute_esdf,
    decode_esdf_grid,
    decode_tsdf_mesh,
    encode_esdf_grid,
    encode_tsdf_mesh,
    extract_surface_nets_mesh,
    finalize_tsdf,
    integrate_depth_rays_into_tsdf,
)


def test_tsdf_ray_integration_carves_hallway_floater() -> None:
    dims = (24, 16, 16)
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    voxel_m = 0.25
    trunc_m = 0.75

    tsdf_sum = np.zeros(dims, dtype=np.float32)
    weights = np.zeros(dims, dtype=np.float32)

    # Plant a 1-view fake floater right in the middle of the hallway at x = 2.5 m
    floater_pt = np.array([[2.5, 2.0, 2.0]])
    integrate_depth_rays_into_tsdf(
        tsdf_sum,
        weights,
        origin,
        voxel_m,
        trunc_m,
        cam_pos=np.array([0.5, 2.0, 2.0]),
        solid_endpoints=floater_pt,
        open_endpoints=floater_pt,
        surface_weight=1.0,
        free_weight=1.0,
    )

    # Now 4 stops observe the REAL far wall at x = 5.0 m directly past the floater
    yy, zz = np.meshgrid(np.linspace(1.2, 2.8, 9), np.linspace(1.2, 2.8, 9))
    wall_pts = np.stack([np.full(yy.size, 5.0), yy.ravel(), zz.ravel()], axis=1)
    for sx in (0.4, 0.8, 1.2, 1.6):
        integrate_depth_rays_into_tsdf(
            tsdf_sum,
            weights,
            origin,
            voxel_m,
            trunc_m,
            cam_pos=np.array([sx, 2.0, 2.0]),
            solid_endpoints=wall_pts,
            open_endpoints=wall_pts,
        )

    tsdf = finalize_tsdf(tsdf_sum, weights)
    # Mid-air floater at x=2.5 (idx 10, 8, 8) must be overwhelmed positive (free air!)
    assert tsdf[10, 8, 8] > 0.35
    # Space in front of wall (x=4.5, idx 18, 8, 8) must be positive
    assert tsdf[18, 8, 8] > 0.0
    # Behind real wall (x=5.25, idx 21, 8, 8) must be negative (solid interior!)
    assert tsdf[21, 8, 8] < 0.0


def test_esdf_quantization_roundtrip_and_accuracy() -> None:
    dims = (20, 20, 12)
    origin = np.array([-2.0, -2.0, 0.0], dtype=np.float64)
    voxel_m = 0.25
    tsdf = np.ones(dims, dtype=np.float32)
    weights = np.full(dims, 3.0, dtype=np.float32)
    # Flat solid wall at x >= 15
    tsdf[15:, :, :] = -1.0

    esdf = compute_esdf(tsdf, weights, voxel_m, min_weight=2.0, esdf_min_m=-0.8, esdf_max_m=2.4)
    assert esdf[14, 10, 6] > 0.0
    assert esdf[16, 10, 6] < 0.0
    assert np.isfinite(esdf).all()

    blob, meta = encode_esdf_grid(esdf, origin, voxel_m, esdf_min_m=-0.8, esdf_max_m=2.4)
    decoded = decode_esdf_grid(blob, meta)
    assert decoded.shape == esdf.shape
    max_err = float(np.max(np.abs(decoded - esdf)))
    # Quantization error bounded by step size = (2.4 - (-0.8)) / 254 ≈ 0.0126 m
    assert max_err <= (3.2 / 254.0) + 1e-4


def test_surface_nets_extracts_oriented_mesh_and_prunes_crumbs() -> None:
    dims = (24, 24, 24)
    origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    voxel_m = 0.25
    tsdf = np.ones(dims, dtype=np.float32)
    weights = np.full(dims, 4.0, dtype=np.float32)

    # Large solid slab (wall) across center -> smooth clean surface
    tsdf[12:, 3:21, 3:21] = -1.0
    # Tiny 1-voxel crumb floating in free air -> must be pruned (< min_island_tris)
    tsdf[4, 4, 4] = -1.0

    pos, nrm, idx = extract_surface_nets_mesh(tsdf, weights, origin, voxel_m, min_weight=2.0, min_island_tris=20)
    assert len(pos) > 0
    assert len(idx) > 20
    assert np.isfinite(pos).all()
    assert np.isfinite(nrm).all()
    # All vertices should lie near the wall x >= 2.0 (crumb at x = 1.0 pruned!)
    assert float(pos[:, 0].min()) > 2.0

    # Normals on the main -X facing side should point outward toward -X (free air)
    front = pos[:, 0] < 3.2
    assert front.any()
    assert float(nrm[front, 0].mean()) < -0.5

    # Unit norm invariant
    lens = np.linalg.norm(nrm, axis=1)
    assert np.allclose(lens, 1.0, atol=1e-4)

    # D2MM binary encode/decode bit-exactness
    blob = encode_tsdf_mesh(pos, nrm, idx)
    p2, n2, i2 = decode_tsdf_mesh(blob)
    assert np.array_equal(pos, p2)
    assert np.array_equal(nrm, n2)
    assert np.array_equal(idx, i2)


def test_build_tsdf_cpu_fallback_hallway_with_floaters() -> None:
    rng = np.random.default_rng(7)
    # 20 m long, 3 m wide hallway (y in [-1.5, +1.5], z in [0, 3])
    xs = np.linspace(0.0, 12.0, 48)
    zs = np.linspace(0.0, 3.0, 16)
    xx, zz = np.meshgrid(xs, zs)
    wall_l = np.stack([xx.ravel(), np.full(xx.size, -1.5), zz.ravel()], axis=1)
    wall_r = np.stack([xx.ravel(), np.full(xx.size, 1.5), zz.ravel()], axis=1)
    fx, fy = np.meshgrid(xs, np.linspace(-1.5, 1.5, 16))
    floor = np.stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)], axis=1)
    ceil = np.stack([fx.ravel(), fy.ravel(), np.full(fx.size, 3.0)], axis=1)
    # 15 isolated mid-air floaters right inside the hallway corridor
    floaters = rng.uniform(low=[1.0, -0.8, 0.8], high=[11.0, 0.8, 2.2], size=(15, 3))

    xyz = np.concatenate([wall_l, wall_r, floor, ceil, floaters], axis=0).astype(np.float32)
    opa = np.full(len(xyz), 0.9, dtype=np.float32)
    sca = np.full(len(xyz), 0.1, dtype=np.float32)
    path = np.stack([np.linspace(0.5, 11.5, 25), np.zeros(25), np.full(25, 1.5)], axis=1)

    res = build_tsdf_cpu_fallback(xyz, opa, sca, path, config=TsdfConfig(voxel_m=0.25, trunc_m=0.60, margin_m=2.0))
    assert res["stats"]["mode"] == "tsdf_cpu_fallback"
    assert res["stats"]["path_blocked_pct"] == 0.0
    assert res["stats"]["solid_voxels"] > 0
    assert res["esdf"].shape == res["grid"].shape
    # Center of hallway (y=0, z=1.5) must have strictly positive ESDF (free air)
    origin = res["origin"]
    mid_idx = np.floor((np.array([6.0, 0.0, 1.5]) - origin) / 0.25).astype(int)
    assert float(res["esdf"][mid_idx[0], mid_idx[1], mid_idx[2]]) > 0.4
