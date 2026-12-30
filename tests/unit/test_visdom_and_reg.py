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
    prune_by_render_weight,
    prune_visdom_floaters,
)
from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.export import export_ply
from d2m.gs.init_points import GaussianModel, rgb_to_sh0
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for render-weight pruning test")
def test_prune_by_render_weight_strips_haze_needles_and_single_view_floaters() -> None:
    dev = torch.device("cuda:0")
    res = 128
    K = torch.tensor([[[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]], device=dev)
    rad = torch.zeros((1, 4), device=dev)
    mask = torch.ones((res, res), dtype=torch.bool, device=dev)

    class _MiniDS:
        def __init__(self) -> None:
            self.train_kf_positions = [0, 1, 2, 3]
            self.train_views = [(i, 0) for i in range(4)]
            self.sparse_xyz = None
            self.scene_scale_m = 4.0
            self.camera_radius_m = 4.0
            self.samples: dict[int, FisheyeFrameSample] = {}
            for i in range(4):
                vm = torch.eye(4, device=dev)
                vm[0, 3] = -float(i) * 2.0
                self.samples[i] = FisheyeFrameSample(
                    kf_pos=i,
                    frame_idx=i,
                    lens_id=0,
                    rgb=torch.full((res, res, 3), 0.5, device=dev),
                    depth_m=torch.empty((0, 0), device=dev),
                    viewmat=vm.unsqueeze(0),
                    K=K,
                    radial=rad,
                    mask=mask,
                    camera_model="pinhole",
                )

        def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0", need_depth: bool = False) -> FisheyeFrameSample:
            return self.samples[kf_pos]

    # Put 120 healthy multi-view Gaussians so the 5% safety guard never triggers.
    gen = torch.Generator(device=dev).manual_seed(0)
    healthy = torch.stack(
        [
            torch.rand((120,), generator=gen, device=dev) * 2.0 + 2.0,
            (torch.rand((120,), generator=gen, device=dev) - 0.5) * 1.5,
            torch.rand((120,), generator=gen, device=dev) * 2.0 + 4.5,
        ],
        dim=1,
    )
    haze = torch.tensor([[3.0, 0.0, 5.0]], device=dev)           # low opacity 0.02
    needle = torch.tensor([[3.0, 0.2, 5.0]], device=dev)         # extreme anisotropy 80
    floater = torch.tensor([[6.0, 0.0, 0.45]], device=dev)       # only visible in cam 3 (x=6.0)
    means = torch.cat([healthy, haze, needle, floater], dim=0)
    n = means.shape[0]
    quats = torch.zeros((n, 4), device=dev)
    quats[:, 0] = 1.0
    scales_log = torch.full((n, 3), float(np.log(0.15)), device=dev)
    scales_log[121] = torch.tensor([float(np.log(0.8)), float(np.log(0.01)), float(np.log(0.01))], device=dev)
    opa_logit = torch.full((n,), 2.0, device=dev)
    opa_logit[120] = float(np.log(0.02 / 0.98))
    sh0 = rgb_to_sh0(torch.full((n, 3), 0.5, device=dev))
    shN = torch.zeros((n, 0, 3), device=dev)
    model = GaussianModel(means, quats, scales_log, opa_logit, sh0, shN, sh_degree=0)

    ds = _MiniDS()
    keep, report = prune_by_render_weight(
        model, ds, min_views=2, min_opacity=0.05, max_anisotropy=25.0, downscale=1, device=dev
    )
    assert int(keep[:120].sum().item()) >= 80
    assert bool(keep[120].item()) is False, "haze splat must be pruned"
    assert bool(keep[121].item()) is False, "needle splat must be pruned"
    assert bool(keep[122].item()) is False, "single-view floater must be pruned"
    assert report["pruned_low_opacity"] >= 1
    assert report["pruned_high_aniso"] >= 1
    assert report["pruned_low_support"] >= 1

    # Also verify exposure_comp=True runs cleanly without NaNs on a tiny 10-step run.
    cfg = TrainConfig(
        total_iters=10, stage1_iters=0, sh_degree=0, refine_start_iter=100,
        exposure_comp=True, use_selective_adam=True, consistent_scene_scale=True,
        lambda_scale_reg=0.0, rasterize_mode="antialiased",
    )
    res_exp = TemporalFisheyeGSTrainer(cfg, device=dev).polish_model(model, ds, iters=10, lambda_aniso=0.003)
    assert np.isfinite(res_exp.train_loss_end)
    assert res_exp.final_gaussians == model.num_gaussians
