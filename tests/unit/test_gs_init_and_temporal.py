"""Unit & CUDA tests for hybrid Gaussian initialization & temporal seeder (M4.P2)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.gs.init_points import (
    GaussianModel,
    init_gaussians_from_landmarks,
    init_gaussians_hybrid,
    rgb_to_sh0,
    sh0_to_rgb,
)
from d2m.gs.temporal import seed_gaussians_from_frame
from d2m.vram import VRAMTracker


def _synthetic_sample(h: int = 128, w: int = 128, tx: float = 0.0) -> dict:
    rgb = np.full((h, w, 3), 0.7, dtype=np.float32)
    depth = np.full((h, w), 3.0, dtype=np.float32)
    vm = np.eye(4, dtype=np.float32)
    vm[0, 3] = tx
    K = np.array([[100.0, 0.0, (w - 1) * 0.5], [0.0, 100.0, (h - 1) * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    mask = np.ones((h, w), dtype=bool)
    return {"rgb": rgb, "depth_m": depth, "viewmat": vm, "K": K, "radial": None, "mask": mask}


@pytest.mark.unit
def test_sh0_rgb_roundtrip() -> None:
    rgb = torch.tensor([[0.0, 0.5, 1.0], [0.2, 0.6, 0.8]], dtype=torch.float32)
    rec = sh0_to_rgb(rgb_to_sh0(rgb))
    assert torch.allclose(rec, rgb, atol=1e-5)


@pytest.mark.unit
def test_init_gaussians_hybrid_combines_landmarks_and_depth_with_cap() -> None:
    landmarks = np.random.default_rng(0).uniform(-2.0, 2.0, size=(100, 3)).astype(np.float32)
    s0 = _synthetic_sample(64, 64)
    model = init_gaussians_hybrid(
        landmarks, [s0], sh_degree=3, max_init_gaussians=120, stride=4, device="cpu"
    )
    assert isinstance(model, GaussianModel)
    assert model.num_gaussians == 120
    params = model.to_param_dict()
    assert set(params.keys()) == {"means", "quats", "scales", "opacities", "sh0", "shN"}
    assert model.shN.shape == (120, 15, 3)
    assert model.colors_sh(0).shape == (120, 1, 3)
    assert model.colors_sh(2).shape == (120, 9, 3)
    assert bool(torch.isfinite(model.means).all())
    assert bool(torch.isfinite(model.scales).all())
    assert bool(torch.isfinite(model.opacities).all())


@pytest.mark.cuda
def test_temporal_seeder_spawns_on_unobserved_view_and_respects_cap() -> None:
    s0 = _synthetic_sample(128, 128, tx=0.0)
    landmarks = np.array([[0.0, 0.0, 3.0]], dtype=np.float32)
    with VRAMTracker(limit_mb=1500.0, label="m4-p2-temporal") as tracker:
        model = init_gaussians_hybrid(
            landmarks, [s0], sh_degree=3, max_init_gaussians=200, stride=16, device="cuda:0"
        )
        start_n = model.num_gaussians
        # Shifted unobserved view should trigger disocclusion / high-error seeding
        s1 = _synthetic_sample(128, 128, tx=10.0)
        stats = seed_gaussians_from_frame(
            model,
            s1["rgb"],
            s1["depth_m"],
            torch.from_numpy(s1["viewmat"]).unsqueeze(0),
            torch.from_numpy(s1["K"]).unsqueeze(0),
            None,
            torch.from_numpy(s1["mask"]),
            stride=8,
            max_new_per_frame=100,
            max_gaussians=start_n + 50,
            active_sh_degree=0,
        )
        assert stats["seed_pixels"] > 0
        assert stats["added_gaussians"] == 50
        assert model.num_gaussians == start_n + 50
        assert bool(torch.isfinite(model.means).all())
    assert tracker.peak_allocated_mb < 1500.0


@pytest.mark.unit
def test_init_gaussians_from_landmarks_knn_scales_rgb_and_sky_shell() -> None:
    rng = np.random.default_rng(7)
    # Tightly packed cluster around origin vs sparse cluster far away
    dense_pts = rng.normal(0.0, 0.05, size=(100, 3)).astype(np.float32)
    sparse_pts = rng.uniform(10.0, 20.0, size=(50, 3)).astype(np.float32)
    xyz = np.concatenate([dense_pts, sparse_pts], axis=0)
    rgb = rng.uniform(0.0, 1.0, size=(150, 3)).astype(np.float32)
    sky_n = 200

    model = init_gaussians_from_landmarks(
        xyz,
        rgb,
        sh_degree=3,
        init_opacity=0.1,
        sky_shell_points=sky_n,
        device="cpu",
    )
    assert model.num_gaussians == 150 + sky_n
    scales = model.activated_scales().detach().numpy()
    assert np.median(scales[:100]) < np.median(scales[100:150]) * 0.25

    rec_rgb = sh0_to_rgb(model.sh0[:150]).detach().numpy()
    assert np.allclose(rec_rgb, rgb, atol=1e-4)

    opa_mean = float(model.activated_opacities().mean().item())
    assert abs(opa_mean - 0.1) < 1e-3

    for p in model.to_param_dict().values():
        assert bool(torch.isfinite(p).all().item())
