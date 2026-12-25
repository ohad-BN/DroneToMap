"""L1 unit tests for VisDom visibility counting, floater pruning & PLY round-trip (M5.P1.2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from d2m.blindspots.visdom import (
    apply_visdom_mask_to_model,
    compute_gaussian_visibility,
    load_ply_to_gaussian_model,
    prune_visdom_floaters,
)
from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.export import export_ply
from d2m.gs.init_points import GaussianModel, rgb_to_sh0


def _make_camera_set() -> FisheyeCameraSet:
    # 4 keyframes along X at [0, 1, 2, 3], looking along +Z (top lens) and -Z (bot lens).
    w2c_top = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 4, axis=0)
    w2c_bot = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 4, axis=0)
    for i in range(4):
        w2c_top[i, 0, 3] = -float(i)
        w2c_bot[i, 0, 3] = -float(i)
        w2c_bot[i, 1, 1] = -1.0
        w2c_bot[i, 2, 2] = -1.0

    # f=125 -> active circle radius ~120.3 px -> max theta ~55.1 deg (clean 1-view vs multi-view geometry).
    res = 256
    K = np.array([[125.0, 0.0, 127.5], [0.0, 125.0, 127.5], [0.0, 0.0, 1.0]], dtype=np.float32)
    return FisheyeCameraSet(
        frame_idx=np.arange(4, dtype=np.int32),
        w2c_top=w2c_top,
        w2c_bot=w2c_bot,
        K=K,
        radial_coeffs=np.zeros((4,), dtype=np.float32),
        width=res,
        height=res,
        fov_valid_frac=0.94,
        enu_origin_m=np.zeros((3,), dtype=np.float64),
    )


def test_compute_gaussian_visibility_and_prune_counts() -> None:
    cams = _make_camera_set()
    # Use only the 4 top lenses for crisp analytic visibility counts.
    train_views = [(i, 0) for i in range(4)]

    # Point 0: behind all cameras (z=-5) -> 0 views
    # Point 1: far right x=3.0, z=0.5 -> only visible to cam 3 (x=3) -> 1 view
    # Point 2: right edge x=3.0, z=1.5 -> visible to cams 2 and 3 (dist <= ~1.8) -> >=2 views
    # Point 3: center x=1.5, z=5.0 -> visible to all 4 views -> 4 views
    # Point 4: far sky floater x=1.5, z=70.0 -> visible to all 4 views, > max_dist_from_path_m=55, low opa
    means = torch.tensor(
        [
            [1.5, 0.0, -5.0],
            [3.0, 0.0, 0.5],
            [3.0, 0.0, 1.5],
            [1.5, 0.0, 5.0],
            [1.5, 0.0, 70.0],
        ],
        dtype=torch.float32,
    )
    vis = compute_gaussian_visibility(means, cams, train_views, min_depth_m=0.4, max_depth_m=80.0, device="cpu")
    assert int(vis[0].item()) == 0
    assert int(vis[1].item()) == 1
    assert int(vis[2].item()) >= 2
    assert int(vis[3].item()) == 4
    assert int(vis[4].item()) == 4

    opas = torch.tensor([0.9, 0.9, 0.9, 0.9, 0.2], dtype=torch.float32)
    path_centers = torch.tensor([[float(i), 0.0, 0.0] for i in range(4)], dtype=torch.float32)
    keep, report = prune_visdom_floaters(
        means,
        opas,
        vis,
        min_views=2,
        max_dist_from_path_m=55.0,
        path_centers=path_centers,
        far_high_vis_protect=5,
        far_high_opa_protect=0.8,
    )
    assert keep.tolist() == [False, False, True, True, False]
    assert report.total_before == 5
    assert report.kept == 2
    assert report.pruned_low_vis == 2
    assert report.pruned_sky_floater == 1
    assert report.view_count_histogram["0"] == 1
    assert report.view_count_histogram["1"] == 1
    assert sum(report.view_count_histogram.values()) == 5

    # Verify model masking helper preserves shapes
    n = 5
    model = GaussianModel(
        means=means,
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n),
        scales_log=torch.zeros((n, 3)),
        opacities_logit=torch.zeros((n,)),
        sh0=rgb_to_sh0(torch.full((n, 3), 0.5)),
        shN=torch.zeros((n, 3, 3)),
        sh_degree=1,
    )
    pruned = apply_visdom_mask_to_model(model, keep)
    assert pruned.num_gaussians == 2
    torch.testing.assert_close(pruned.means, means[keep])


@pytest.mark.parametrize("sh_degree", [0, 3])
def test_ply_export_load_roundtrip(tmp_path: Path, sh_degree: int) -> None:
    torch.manual_seed(7 + sh_degree)
    n = 12
    means = torch.randn((n, 3), dtype=torch.float32)
    quats = torch.randn((n, 4), dtype=torch.float32)
    quats = quats / torch.linalg.norm(quats, dim=-1, keepdim=True)
    scales_log = torch.linspace(-4.0, -1.0, n * 3).reshape(n, 3)
    opa_logit = torch.full((n,), 1.2, dtype=torch.float32)
    sh0 = rgb_to_sh0(torch.rand((n, 3), dtype=torch.float32))
    k_rest = (sh_degree + 1) ** 2 - 1
    shN = torch.randn((n, k_rest, 3), dtype=torch.float32) * 0.05

    src = GaussianModel(means, quats, scales_log, opa_logit, sh0, shN, sh_degree=sh_degree)
    ply_path = tmp_path / f"roundtrip_sh{sh_degree}.ply"
    export_ply(src, ply_path, min_opacity=0.01)

    dst = load_ply_to_gaussian_model(ply_path, device="cpu")
    assert dst.num_gaussians == n
    assert dst.sh_degree == sh_degree
    torch.testing.assert_close(dst.means, src.means, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst.quats, src.quats, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst.scales, src.scales, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst.opacities, src.opacities, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst.sh0, src.sh0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(dst.shN, src.shN, atol=1e-5, rtol=1e-5)
