"""Unit tests for Milestone M9.P4: single_lens defaults, per-lens exposure comp, dual eval & gentle pruning."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.blindspots.visdom import prune_by_render_weight
from d2m.cli.train_gs import build_parser, resolve_run_defaults
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.eval import evaluate_heldout
from d2m.gs.init_points import GaussianModel
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig, _apply_se3_delta
from d2m.gs.single_lens_crops import build_single_lens_crop_rotations


class _SyntheticSingleLensDataset:
    """Tiny 10-crop single-lens dataset with configurable per-lens brightness scaling."""

    def __init__(
        self,
        *,
        size: int = 32,
        top_gain: float = 1.0,
        bot_gain: float = 1.0,
        eval_gain: float = 1.0,
    ) -> None:
        self.width = size
        self.height = size
        self.camera_model = "pinhole"
        self.view_names = (
            "top_up",
            "top_h0",
            "top_h90",
            "top_h180",
            "top_h270",
            "bot_down",
            "bot_h0",
            "bot_h90",
            "bot_h180",
            "bot_h270",
        )
        self.depth_scale = 1.0
        self.scene_scale_m = 4.0
        self.camera_radius_m = 4.0
        self.train_kf_positions = [0]
        self.train_views = [(0, cid) for cid in range(10)]
        self.eval_views = [(0, 0), (0, 5)]
        self.sparse_xyz = np.array(
            [
                [0.0, 0.0, 3.0],
                [0.5, -0.4, 3.2],
                [-0.5, 0.3, 3.1],
                [0.2, 0.5, 3.3],
            ],
            dtype=np.float32,
        )
        self.sparse_rgb = np.full((4, 3), 0.5, dtype=np.float32)
        self._size = size
        self._top_gain = float(top_gain)
        self._bot_gain = float(bot_gain)
        self._eval_gain = float(eval_gain)
        f = float(size) * 0.5
        c = (float(size) - 1.0) * 0.5
        self._K = torch.tensor([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0)
        self._vm = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        self._rad = torch.zeros((1, 4), dtype=torch.float32)
        self._mask = torch.ones((size, size), dtype=torch.bool)
        # Base mid-tone pattern with spatial structure for SSIM
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, size),
            torch.linspace(0.0, 1.0, size),
            indexing="ij",
        )
        self._base = torch.stack(
            [
                0.25 + 0.35 * xx,
                0.25 + 0.35 * yy,
                0.25 + 0.25 * (xx * (1.0 - yy) + 0.2),
            ],
            dim=-1,
        )

    def get_view(self, kf_pos: int, view_id: int, device: str | torch.device = "cpu", **_: object) -> FisheyeFrameSample:
        dev = torch.device(device)
        gain = self._top_gain if int(view_id) < 5 else self._bot_gain
        rgb = (self._base * gain).clamp(0.0, 1.0).to(dev)
        return FisheyeFrameSample(
            kf_pos=int(kf_pos),
            frame_idx=int(kf_pos),
            lens_id=int(view_id),
            rgb=rgb,
            depth_m=torch.zeros((0,), dtype=torch.float32, device=dev),
            viewmat=self._vm.to(dev),
            K=self._K.to(dev),
            radial=self._rad.to(dev),
            mask=self._mask.to(dev),
            camera_model="pinhole",
            all_valid_mask=True,
        )


def test_single_lens_cli_defaults_match_m9_p4_spec() -> None:
    parser = build_parser()
    args_sl = parser.parse_args(
        ["run", "m.json", "--poses", "p.json", "--out", "out", "--camera-mode", "single_lens"]
    )
    eff_sl = resolve_run_defaults(args_sl)
    assert eff_sl["iters"] == 20_000
    assert eff_sl["max_gaussians"] == 900_000
    assert eff_sl["grow_grad2d"] == pytest.approx(0.00075)
    assert eff_sl["refine_every"] == 150
    assert eff_sl["reset_every"] == 3_000
    assert eff_sl["lambda_aniso"] == pytest.approx(0.0005)
    assert eff_sl["exposure_comp"] is True
    assert eff_sl["prune_min_opacity"] == pytest.approx(0.015)
    assert eff_sl["prune_max_anisotropy"] == pytest.approx(40.0)
    assert eff_sl["prune_min_px"] == pytest.approx(0.2)
    assert eff_sl["min_opacity"] == pytest.approx(0.01)
    assert eff_sl["cache_items"] == 2048
    assert eff_sl["refine_stop_iter"] == 13_000

    args_cm = parser.parse_args(
        ["run", "m.json", "--poses", "p.json", "--out", "out", "--camera-mode", "cubemap"]
    )
    eff_cm = resolve_run_defaults(args_cm)
    assert eff_cm["iters"] == 9_000
    assert eff_cm["max_gaussians"] == 500_000
    assert eff_cm["grow_grad2d"] == pytest.approx(0.0008)
    assert eff_cm["refine_every"] == 100
    assert eff_cm["reset_every"] == 3_000
    assert eff_cm["lambda_aniso"] == pytest.approx(0.003)
    assert eff_cm["exposure_comp"] is False
    assert eff_cm["prune_min_opacity"] == pytest.approx(0.05)
    assert eff_cm["prune_max_anisotropy"] == pytest.approx(25.0)
    assert eff_cm["prune_min_px"] == pytest.approx(0.5)
    assert eff_cm["min_opacity"] == pytest.approx(0.02)
    assert eff_cm["cache_items"] == 1536
    assert eff_cm["refine_stop_iter"] is None


def test_per_lens_exposure_comp_absorbs_top_bot_gap() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat trainer test")
    ds = _SyntheticSingleLensDataset(size=32, top_gain=1.35, bot_gain=0.75)
    cfg = TrainConfig(
        total_iters=80,
        stage1_iters=0,
        sh_degree=0,
        max_gaussians=200,
        refine_start_iter=500,
        init_mode="landmarks",
        sky_shell_points=0,
        lambda_aniso=0.0005,
        exposure_comp=True,
        consistent_scene_scale=True,
        rasterize_mode="antialiased",
        use_selective_adam=True,
        seed=123,
    )
    trainer = TemporalFisheyeGSTrainer(cfg, device="cuda:0")
    res = trainer.train(ds)
    assert res.exposure_state is not None
    keys = res.exposure_state["key_to_idx"]
    assert (0, 0) in keys and (0, 1) in keys
    assert keys[(0, 0)] != keys[(0, 1)]
    exp_a = res.exposure_state["exp_a"]
    exp_b = res.exposure_state["exp_b"]
    assert exp_a.shape == (2, 3, 3)
    assert exp_b.shape == (2, 3)
    # Top lens (brighter) and bottom lens (darker) must diverge cleanly in affine params
    assert not torch.allclose(exp_a[keys[(0, 0)]], exp_a[keys[(0, 1)]], atol=1e-4)
    assert not torch.allclose(exp_b[keys[(0, 0)]], exp_b[keys[(0, 1)]], atol=1e-4)

    # Polish pass must accept frozen exposure_state without error
    pol = trainer.polish_model(
        res.model,
        ds,
        iters=10,
        lambda_aniso=0.0005,
        exposure_state=res.exposure_state,
    )
    assert pol.final_gaussians == res.model.num_gaussians


def test_eval_reports_raw_and_exposure_matched_metrics() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat evaluator test")
    from d2m.gs.rasterizer import render_fisheye

    dev = torch.device("cuda:0")
    size = 32
    f = float(size) * 0.5
    c = (float(size) - 1.0) * 0.5
    K = torch.tensor([[[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]]], device=dev)
    vm = torch.eye(4, device=dev).unsqueeze(0)

    # 3 visible Gaussians forming a mid-tone scene
    means = torch.tensor([[0.0, 0.0, 3.0], [0.4, -0.3, 3.2], [-0.4, 0.3, 3.1]], device=dev)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, device=dev)
    scales_log = torch.log(torch.full((3, 3), 0.35, device=dev))
    opas_logit = torch.logit(torch.full((3,), 0.85, device=dev))
    sh0 = torch.tensor([[[0.2, 0.0, -0.2]], [[-0.1, 0.3, 0.1]], [[0.3, -0.2, 0.2]]], device=dev)
    shN = torch.zeros((3, 0, 3), device=dev)
    model = GaussianModel(means, quats, scales_log, opas_logit, sh0, shN, sh_degree=0)

    with torch.no_grad():
        rendered, _, _, _ = render_fisheye(
            means=model.means,
            quats=model.activated_quats(),
            scales=model.activated_scales(),
            opacities=model.activated_opacities(),
            colors=model.colors_sh(0),
            viewmat=vm,
            K=K,
            width=size,
            height=size,
            sh_degree=0,
            camera_model="pinhole",
            render_mode="RGB",
        )
    # Construct GT equal to 1.3x brighter version of the rendered view
    gt_bright = (rendered.clamp(0.0, 1.0) * 1.3).clamp(0.0, 1.0)
    ds = _SyntheticSingleLensDataset(size=size)
    ds._base = gt_bright.cpu()
    ds._top_gain = 1.0
    ds._bot_gain = 1.0

    summary = evaluate_heldout(model, ds, device=dev)
    assert summary.mean_psnr_exp_matched_db is not None
    assert summary.mean_ssim_exp_matched is not None
    assert summary.per_view[0].psnr_exp_matched_db is not None
    assert summary.mean_psnr_exp_matched_db > summary.mean_psnr_db + 3.0


def test_visdom_prune_gentle_thresholds_keep_fine_splats() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for render-weight pruning test")
    dev = torch.device("cuda:0")
    ds = _SyntheticSingleLensDataset(size=64)
    # 120 Gaussians (>100 safety floor in prune_by_render_weight):
    # 0..118: solid isotropic controls in lower half (unoccluding top half)
    # 119: fine low-opacity anisotropic splat in open upper half (opa=0.03, aniso=30 -> kept by 0.015/40, pruned by 0.05/25)
    n_ctrl = 119
    means_ctrl = torch.zeros((n_ctrl, 3), device=dev)
    means_ctrl[:, 0] = torch.linspace(-2.0, 2.0, n_ctrl, device=dev)
    means_ctrl[:, 1] = torch.linspace(-2.0, -0.6, n_ctrl, device=dev)
    means_ctrl[:, 2] = 4.0
    means = torch.cat([means_ctrl, torch.tensor([[0.0, 1.2, 3.0]], device=dev)], dim=0)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * (n_ctrl + 1), device=dev)
    scales_ctrl = torch.full((n_ctrl, 3), 0.12, device=dev)
    scales = torch.cat([scales_ctrl, torch.tensor([[0.60, 0.02, 0.02]], device=dev)], dim=0)
    opas_ctrl = torch.full((n_ctrl,), 0.85, device=dev)
    opas = torch.cat([opas_ctrl, torch.tensor([0.03], device=dev)], dim=0)
    model = GaussianModel(
        means=means,
        quats=quats,
        scales_log=torch.log(scales),
        opacities_logit=torch.logit(opas),
        sh0=torch.zeros((n_ctrl + 1, 1, 3), device=dev),
        shN=torch.zeros((n_ctrl + 1, 0, 3), device=dev),
        sh_degree=0,
    )
    keep_gentle, _ = prune_by_render_weight(
        model,
        ds,
        min_views=1,
        min_opacity=0.015,
        max_anisotropy=40.0,
        downscale=1,
        min_px=0.01,
        device=dev,
    )
    keep_legacy, _ = prune_by_render_weight(
        model,
        ds,
        min_views=1,
        min_opacity=0.05,
        max_anisotropy=25.0,
        downscale=1,
        min_px=0.01,
        device=dev,
    )
    assert bool(keep_gentle[-1].item()) is True
    assert bool(keep_legacy[-1].item()) is False


def test_apply_se3_delta_with_rcrop_is_rigid_across_crops() -> None:
    torch.manual_seed(99)
    # Construct arbitrary orthonormal T_lens (w2c)
    q_mat, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float32))
    if float(torch.det(q_mat).item()) < 0:
        q_mat[:, 0] *= -1.0
    T_lens = torch.eye(4, dtype=torch.float32).unsqueeze(0)
    T_lens[0, :3, :3] = q_mat
    T_lens[0, :3, 3] = torch.tensor([1.2, -0.7, 3.4], dtype=torch.float32)

    delta6 = torch.tensor([0.012, -0.009, 0.015, 0.05, -0.04, 0.03], dtype=torch.float32)
    T_lens_perturbed = _apply_se3_delta(T_lens, delta6)

    R_crops = torch.from_numpy(build_single_lens_crop_rotations(52.0)).to(dtype=torch.float32)
    assert R_crops.shape == (10, 3, 3)

    for cid in range(10):
        R_c = R_crops[cid]
        R_c4 = torch.eye(4, dtype=torch.float32)
        R_c4[:3, :3] = R_c
        T_crop = (R_c4 @ T_lens[0]).unsqueeze(0)
        expected = (R_c4 @ T_lens_perturbed[0]).unsqueeze(0)
        actual = _apply_se3_delta(T_crop, delta6, R_crop=R_c)
        assert float(torch.max(torch.abs(actual - expected)).item()) < 1e-6
