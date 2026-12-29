"""Unit & math tests for M2.1.P2 dense post-BA colored seed cloud & fast cKDTree init."""
from __future__ import annotations

import time

import numpy as np
import torch

from d2m.cli.pose_solve import build_parser
from d2m.gs.init_points import init_gaussians_from_landmarks
from d2m.pose.handeye import _project_kb_np, triangulate_tracks_midpoint


def test_pose_solve_dense_seed_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["solve", "dummy_manifest.json", "--out", "dummy_out"])
    assert args.dense_landmarks_cap == 120000
    assert args.max_features == 4000
    assert args.max_tracks == 8000


def test_triangulate_tracks_midpoint_parallax_filter() -> None:
    intr = {"f": 300.0, "cx": 512.0, "cy": 512.0, "k1": 0.0, "k2": 0.0}

    def project(T: np.ndarray, p: np.ndarray) -> tuple[float, float, bool]:
        uv, ok = _project_kb_np((T[:3, :3] @ p + T[:3, 3])[None], np.array([[300.0, 512.0, 512.0, 0.0, 0.0, 0.0, 0.0]]))
        return float(uv[0, 0]), float(uv[0, 1]), bool(ok[0])

    # Camera 0 at origin, camera 1 shifted by 1.0 m on X (wide parallax for close point)
    T0 = np.eye(4, dtype=np.float64)
    T1 = np.eye(4, dtype=np.float64)
    T1[0, 3] = -1.0

    # Wide-parallax point at (0.5, 0.0, 5.0) -> ~11.4 deg parallax
    p_wide = np.array([0.5, 0.0, 5.0], dtype=np.float64)
    u0w, v0w, ok0w = project(T0, p_wide)
    u1w, v1w, ok1w = project(T1, p_wide)
    assert ok0w and ok1w

    # Narrow-parallax point at (0.5, 0.0, 90.0) -> ~0.64 deg parallax (< 1.5 deg)
    p_narrow = np.array([0.5, 0.0, 90.0], dtype=np.float64)
    u0n, v0n, ok0n = project(T0, p_narrow)
    u1n, v1n, ok1n = project(T1, p_narrow)
    assert ok0n and ok1n

    tracks = [
        [(0, 0, u0w, v0w), (1, 0, u1w, v1w)],
        [(0, 0, u0n, v0n), (1, 0, u1n, v1n)],
    ]
    w2c = {0: np.stack([T0, T1], axis=0)}
    intrs = {0: intr}

    res_no_filter = triangulate_tracks_midpoint(
        tracks, w2c, intrs, min_depth_m=0.3, max_depth_m=200.0, max_reproj_px=2.5, min_parallax_deg=0.0
    )
    assert len(res_no_filter["xyz"]) == 2

    res_filtered = triangulate_tracks_midpoint(
        tracks, w2c, intrs, min_depth_m=0.3, max_depth_m=200.0, max_reproj_px=2.5, min_parallax_deg=1.5
    )
    assert len(res_filtered["xyz"]) == 1
    assert np.allclose(res_filtered["xyz"][0], p_wide, atol=1e-2)


def test_init_gaussians_from_landmarks_150k_fast_cpu() -> None:
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-20.0, 20.0, size=(150_000, 3)).astype(np.float32)
    rgb = rng.uniform(0.0, 1.0, size=(150_000, 3)).astype(np.float32)

    t0 = time.perf_counter()
    model = init_gaussians_from_landmarks(
        xyz,
        rgb,
        max_init_gaussians=120_000,
        sky_shell_points=0,
        device="cpu",
        seed=0,
    )
    dt = time.perf_counter() - t0
    assert model.num_gaussians == 120_000
    assert dt < 5.0, f"cKDTree init too slow: {dt:.2f}s"
    assert bool(torch.isfinite(model.means).all())
    assert bool(torch.isfinite(model.scales).all())
