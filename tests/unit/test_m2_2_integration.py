"""Integration & CUDA smoke tests for M2.2 (MCMC + Skybox + Bilagrid)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from d2m.cli.train_gs import build_parser
from d2m.gs.eval import evaluate_heldout
from d2m.gs.skybox import DirectionalSkybox
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig


class _SyntheticSingleLensDataset:
    def __init__(self, device: str = "cuda:0", h: int = 64, w: int = 64) -> None:
        self.device = torch.device(device)
        self.width = w
        self.height = h
        self.camera_model = "pinhole"
        self.view_names = (
            "top_up", "top_h0", "top_h90", "top_h180", "top_h270",
            "bot_dn", "bot_h0", "bot_h90", "bot_h180", "bot_h270",
        )
        self.train_kf_positions = [0, 1]
        self.train_views = [(0, 0), (0, 1), (1, 0), (1, 1)]
        self.eval_views = [(1, 0)]
        self.scene_scale_m = 6.0
        self.camera_radius_m = 3.0
        rng = np.random.default_rng(7)
        xyz = rng.uniform(-0.8, 0.8, size=(120, 3)).astype(np.float32)
        xyz[:, 2] += 3.0
        rgb = rng.uniform(0.2, 0.8, size=(120, 3)).astype(np.float32)
        self.sparse_xyz = xyz
        self.sparse_rgb = rgb

        self._K = torch.tensor(
            [[[32.0, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]]],
            dtype=torch.float32,
        )
        self._v0 = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        self._v1 = torch.eye(4, dtype=torch.float32).unsqueeze(0)
        self._v1[0, 0, 3] = 0.25
        # Bright blue sky top half, warmer ground bottom half.
        img = torch.zeros((h, w, 3), dtype=torch.float32)
        img[: h // 2] = torch.tensor([0.55, 0.75, 0.96])
        img[h // 2 :] = torch.tensor([0.35, 0.42, 0.30])
        self._img = img
        self._mask = torch.ones((h, w), dtype=torch.bool)
        self._cache = {(0, 0): (img.numpy() * 255).astype(np.uint8)}

    def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0", need_depth: bool = False):
        dev = torch.device(device)
        vm = (self._v0 if lens_id == 0 else self._v1).to(dev)
        return SimpleNamespace(
            kf_pos=kf_pos,
            frame_idx=kf_pos * 10,
            lens_id=lens_id,
            rgb=self._img.to(dev),
            mask=self._mask.to(dev),
            all_valid_mask=True,
            depth_m=torch.empty(0, device=dev),
            viewmat=vm,
            K=self._K.to(dev),
            radial=None,
            camera_model="pinhole",
        )


def test_cli_flags_parse_defaults_and_overrides() -> None:
    parser = build_parser()
    a_def = parser.parse_args(["run", "m.json", "--poses", "p.json", "--out", "o"])
    assert a_def.skybox is False
    assert a_def.appearance_mode is None
    assert a_def.bilagrid_shape == "auto"

    a_v2 = parser.parse_args([
        "run", "m.json", "--poses", "p.json", "--out", "o",
        "--skybox", "--skybox-res", "32",
        "--appearance-mode", "bilagrid", "--bilagrid-shape", "8x8x6",
    ])
    assert a_v2.skybox is True
    assert a_v2.skybox_res == 32
    assert a_v2.appearance_mode == "bilagrid"
    assert a_v2.bilagrid_shape == "8x8x6"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_mcmc_skybox_bilagrid_train_polish_eval_smoke(tmp_path: Path) -> None:
    ds = _SyntheticSingleLensDataset(device="cuda:0")
    cfg = TrainConfig(
        total_iters=80,
        stage1_iters=0,
        sh_degree=1,
        sh_ramp_every=40,
        max_gaussians=400,
        init_mode="landmarks",
        sky_shell_points=0,
        strategy="mcmc",
        mcmc_noise_lr=5000.0,
        mcmc_opacity_reg=0.002,
        mcmc_scale_reg=0.002,
        refine_start_iter=20,
        refine_every=20,
        consistent_scene_scale=True,
        appearance_mode="bilagrid",
        bilagrid_shape="8x8x6",
        bilagrid_lr=5e-3,
        bilagrid_tv_weight=5.0,
        bilagrid_anchor_weight=0.05,
        skybox=True,
        skybox_res=16,
        skybox_lr=2e-2,
        skybox_tv_weight=0.05,
        vram_limit_mb=4000.0,
    )
    trainer = TemporalFisheyeGSTrainer(cfg, device="cuda:0")
    res = trainer.train(ds)

    assert res.skybox_state is not None
    assert res.bilagrid_state is not None
    assert res.peak_vram_mb < 2000.0

    # Verify polish accepts frozen skybox + bilagrid cleanly.
    pol = trainer.polish_model(
        res.model,
        ds,
        iters=20,
        skybox_state=res.skybox_state,
        bilagrid_state=res.bilagrid_state,
    )
    assert pol.peak_vram_mb < 2000.0

    # Verify honest eval with skybox (no bilagrid applied to held-out view).
    sb = DirectionalSkybox.from_state(res.skybox_state, device="cuda:0")
    ev = evaluate_heldout(pol.model, ds, active_sh_degree=1, skybox=sb, device="cuda:0")
    assert np.isfinite(ev.mean_psnr_db)
    assert np.isfinite(ev.mean_ssim)

    npz = sb.save_npz(tmp_path / "skybox.npz")
    png = tmp_path / "skybox_equirect.png"
    sb.export_equirect_image(png, height=64, width=128)
    assert npz.is_file()
    assert png.is_file()
