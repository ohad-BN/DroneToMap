"""Unit, math, and CUDA smoke tests for M2.1.P3 MCMCStrategy and fast schedule."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from types import SimpleNamespace

from d2m.cli.train_gs import build_parser
from d2m.gs.trainer import (
    TemporalFisheyeGSTrainer,
    TrackedMCMCStrategy,
    TrainConfig,
    compute_rate_boost_multiplier,
)


def test_rate_boost_multiplier_curve() -> None:
    # Disabled when rate_boost <= 1 or hold <= 0
    assert compute_rate_boost_multiplier(0, 1.0, 5000) == 1.0
    assert compute_rate_boost_multiplier(0, 2.0, 0) == 1.0
    # Hold phase
    assert compute_rate_boost_multiplier(0, 2.0, 1000) == pytest.approx(2.0)
    assert compute_rate_boost_multiplier(999, 2.0, 1000) == pytest.approx(2.0)
    # Cooldown phase [1000, 2000)
    assert compute_rate_boost_multiplier(1000, 2.0, 1000) == pytest.approx(2.0)
    assert compute_rate_boost_multiplier(1500, 2.0, 1000) == pytest.approx(1.5)
    # Post-cooldown
    assert compute_rate_boost_multiplier(2000, 2.0, 1000) == pytest.approx(1.0)
    assert compute_rate_boost_multiplier(5000, 2.0, 1000) == pytest.approx(1.0)


def test_train_gs_cli_mcmc_flags_and_backward_compat() -> None:
    parser = build_parser()
    # Backward-compatible default
    d_args = parser.parse_args(["run", "m.json", "--poses", "p.json", "--out", "o"])
    assert d_args.strategy == "default"
    assert d_args.rate_boost == pytest.approx(1.0)
    assert d_args.schedule_scale == pytest.approx(1.0)

    # V2 MCMC flags
    v2_args = parser.parse_args(
        [
            "run", "m.json", "--poses", "p.json", "--out", "o",
            "--strategy", "mcmc",
            "--mcmc-noise-lr", "200000",
            "--mcmc-opacity-reg", "0.008",
            "--mcmc-scale-reg", "0.005",
            "--rate-boost", "2.0",
            "--rate-boost-steps", "5000",
            "--schedule-scale", "0.5",
        ]
    )
    assert v2_args.strategy == "mcmc"
    assert v2_args.mcmc_noise_lr == pytest.approx(200000.0)
    assert v2_args.mcmc_opacity_reg == pytest.approx(0.008)
    assert v2_args.mcmc_scale_reg == pytest.approx(0.005)
    assert v2_args.rate_boost == pytest.approx(2.0)
    assert v2_args.rate_boost_steps == 5000
    assert v2_args.schedule_scale == pytest.approx(0.5)


class _SynthPinholeDataset:
    def __init__(self, n_kfs: int = 4, res: int = 128) -> None:
        self.width = res
        self.height = res
        self.camera_model = "pinhole"
        self.scene_scale_m = 5.0
        self.camera_radius_m = 3.0
        self.depth_scale = 1.0
        self.train_kf_positions = list(range(n_kfs))
        self.train_views = [(k, 0) for k in range(n_kfs)]
        rng = np.random.default_rng(7)
        pts = rng.uniform(-1.0, 1.0, size=(200, 3)).astype(np.float32)
        pts[:, 2] += 3.0
        self.sparse_xyz = pts
        self.sparse_rgb = rng.uniform(0.2, 0.9, size=(200, 3)).astype(np.float32)

        self._K = torch.tensor([[[res * 0.8, 0.0, res * 0.5], [0.0, res * 0.8, res * 0.5], [0.0, 0.0, 1.0]]], dtype=torch.float32)
        self._views: list[torch.Tensor] = []
        self._rgbs: list[torch.Tensor] = []
        for k in range(n_kfs):
            vm = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            vm[0, 0, 3] = (k - n_kfs * 0.5) * 0.25
            self._views.append(vm)
            rgb = torch.full((res, res, 3), 0.3 + 0.1 * k, dtype=torch.float32)
            rgb[res // 4 : 3 * res // 4, res // 4 : 3 * res // 4, 0] = 0.85
            self._rgbs.append(rgb)

    def get_view(self, kf_pos: int, view_id: int, device: str | torch.device = "cuda:0") -> SimpleNamespace:
        dev = torch.device(device)
        return SimpleNamespace(
            kf_pos=kf_pos,
            lens_id=view_id,
            rgb=self._rgbs[kf_pos].to(dev),
            depth_m=torch.empty(0, device=dev),
            mask=torch.ones((self.height, self.width), dtype=torch.bool, device=dev),
            viewmat=self._views[kf_pos].to(dev),
            K=self._K.to(dev),
            radial=None,
            camera_model="pinhole",
            all_valid_mask=True,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for MCMC smoke test")
def test_mcmc_strategy_cuda_smoke_and_growth() -> None:
    ds = _SynthPinholeDataset(n_kfs=4, res=128)
    cfg = TrainConfig(
        total_iters=180,
        stage1_iters=0,
        sh_degree=1,
        sh_ramp_every=60,
        init_mode="landmarks",
        sky_shell_points=0,
        max_gaussians=320,
        refine_start_iter=20,
        refine_stop_iter=160,
        refine_every=30,
        strategy="mcmc",
        mcmc_noise_lr=1e4,
        mcmc_opacity_reg=0.01,
        mcmc_scale_reg=0.01,
        rate_boost=2.0,
        rate_boost_steps=60,
        schedule_scale=1.0,
        use_selective_adam=True,  # Must safely switch to fused Adam for MCMC
        consistent_scene_scale=True,
        rasterize_mode="antialiased",
        seed=42,
    )
    trainer = TemporalFisheyeGSTrainer(cfg, device="cuda:0")
    res = trainer.train(ds)

    assert res.strategy == "mcmc"
    assert res.final_gaussians > 200
    assert res.final_gaussians <= 320
    assert res.peak_vram_mb < 2000.0
    assert bool(torch.isfinite(res.model.means).all())
    assert bool(torch.isfinite(res.model.scales).all())
    assert bool(torch.isfinite(res.model.opacities).all())
    assert issubclass(TrackedMCMCStrategy, object)
