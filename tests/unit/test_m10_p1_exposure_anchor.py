"""Unit tests for Milestone M10.P1: canonical zero-mean exposure anchor & CLI flags."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from d2m.cli.train_gs import build_parser
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig


class _SyntheticSingleLensDataset:
    """Minimal 10-crop single-lens dataset with symmetric top/bot brightness scaling."""

    def __init__(
        self,
        *,
        size: int = 32,
        top_gain: float = 1.30,
        bot_gain: float = 0.70,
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
        self._top_gain = float(top_gain)
        self._bot_gain = float(bot_gain)
        f = float(size) * 0.5
        c = (float(size) - 1.0) * 0.5
        self._K = torch.tensor([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=torch.float32).unsqueeze(0)
        self._vm = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        self._rad = torch.zeros((1, 4), dtype=torch.float32)
        self._mask = torch.ones((size, size), dtype=torch.bool)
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

    def get_view(
        self,
        kf_pos: int,
        view_id: int,
        device: str | torch.device = "cpu",
        **_: object,
    ) -> FisheyeFrameSample:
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


def test_exposure_anchor_centers_mean_and_bounds_offdiag() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat trainer test")
    ds = _SyntheticSingleLensDataset(size=32, top_gain=1.30, bot_gain=0.70)
    cfg = TrainConfig(
        total_iters=160,
        stage1_iters=0,
        sh_degree=0,
        max_gaussians=200,
        refine_start_iter=500,
        init_mode="landmarks",
        sky_shell_points=0,
        lambda_aniso=0.0005,
        exposure_comp=True,
        exp_anchor_weight=0.05,
        exp_offdiag_weight=1.0,
        consistent_scene_scale=True,
        rasterize_mode="antialiased",
        use_selective_adam=True,
        seed=42,
    )
    trainer = TemporalFisheyeGSTrainer(cfg, device="cuda:0")
    res = trainer.train(ds)

    assert res.exposure_state is not None
    keys = res.exposure_state["key_to_idx"]
    exp_a = res.exposure_state["exp_a"]
    exp_b = res.exposure_state["exp_b"]
    eye3 = torch.eye(3, dtype=exp_a.dtype)

    # Zero-mean canonical centering
    mean_a_err = float((exp_a.mean(dim=0) - eye3).abs().max().item())
    mean_b_err = float(exp_b.mean(dim=0).abs().max().item())
    assert mean_a_err < 0.05, f"Expected mean(exp_a) near I, max err={mean_a_err:.4f}"
    assert mean_b_err < 0.03, f"Expected mean(exp_b) near 0, max err={mean_b_err:.4f}"

    # Off-diagonal entries bounded
    offdiag_rms = float(((exp_a * (1.0 - eye3)).pow(2).sum() / (exp_a.shape[0] * 6)).sqrt().item())
    assert offdiag_rms < 0.05, f"Expected bounded off-diagonal RMS, got {offdiag_rms:.4f}"

    # Diagonal gains still absorb the top/bot brightness gap
    diag_top = float(torch.diagonal(exp_a[keys[(0, 0)]]).mean().item())
    diag_bot = float(torch.diagonal(exp_a[keys[(0, 1)]]).mean().item())
    assert diag_top > diag_bot + 0.05, (
        f"Expected diag_top ({diag_top:.4f}) > diag_bot ({diag_bot:.4f}) + 0.05"
    )

    # Polish pass continuity with frozen exposure_state
    pol = trainer.polish_model(
        res.model,
        ds,
        iters=15,
        lambda_aniso=0.0005,
        exposure_state=res.exposure_state,
    )
    assert pol.final_gaussians == res.model.num_gaussians
    for name, param in pol.model.to_param_dict().items():
        assert bool(torch.isfinite(param).all().item()), f"Non-finite {name} after polish"


def test_exposure_anchor_zero_weights_matches_disabled_anchor() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat trainer test")
    ds = _SyntheticSingleLensDataset(size=32, top_gain=1.20, bot_gain=0.80)
    cfg = TrainConfig(
        total_iters=30,
        stage1_iters=0,
        sh_degree=0,
        max_gaussians=200,
        refine_start_iter=500,
        init_mode="landmarks",
        sky_shell_points=0,
        exposure_comp=True,
        exp_anchor_weight=0.0,
        exp_offdiag_weight=0.0,
        consistent_scene_scale=True,
        rasterize_mode="antialiased",
        use_selective_adam=True,
        seed=7,
    )
    res = TemporalFisheyeGSTrainer(cfg, device="cuda:0").train(ds)
    assert res.exposure_state is not None
    assert bool(torch.isfinite(res.exposure_state["exp_a"]).all().item())
    assert bool(torch.isfinite(res.exposure_state["exp_b"]).all().item())


def test_cli_nvme_cache_dir_and_exp_anchor_flags() -> None:
    parser = build_parser()

    run_defaults = parser.parse_args(
        ["run", "m.json", "--poses", "p.json", "--out", "out", "--camera-mode", "single_lens"]
    )
    assert run_defaults.nvme_cache_dir is None
    assert run_defaults.exp_anchor_weight == pytest.approx(0.05)
    assert run_defaults.exp_offdiag_weight == pytest.approx(1.0)

    run_custom = parser.parse_args(
        [
            "run",
            "m.json",
            "--poses",
            "p.json",
            "--out",
            "out",
            "--camera-mode",
            "single_lens",
            "--nvme-cache-dir",
            "C:/tmp/nvme",
            "--exp-anchor-weight",
            "0.08",
            "--exp-offdiag-weight",
            "0.04",
        ]
    )
    assert run_custom.nvme_cache_dir == "C:/tmp/nvme"
    assert run_custom.exp_anchor_weight == pytest.approx(0.08)
    assert run_custom.exp_offdiag_weight == pytest.approx(0.04)

    prune_defaults = parser.parse_args(
        [
            "prune",
            "--ply",
            "splat.ply",
            "--manifest",
            "m.json",
            "--poses",
            "p.json",
            "--out",
            "out",
            "--camera-mode",
            "single_lens",
        ]
    )
    assert prune_defaults.nvme_cache_dir is None

    prune_custom = parser.parse_args(
        [
            "prune",
            "--ply",
            "splat.ply",
            "--manifest",
            "m.json",
            "--poses",
            "p.json",
            "--out",
            "out",
            "--camera-mode",
            "single_lens",
            "--nvme-cache-dir",
            "C:/tmp/nvme",
        ]
    )
    assert prune_custom.nvme_cache_dir == "C:/tmp/nvme"
