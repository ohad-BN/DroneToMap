"""L1/L3 tests for Tier-1 regularizers + decoupled Tier-2 blindspot repair & VRAM (M5.P4)."""
from __future__ import annotations

from pathlib import Path

import cv2  # type: ignore
import numpy as np
import pytest
import torch

from d2m.blindspots.probes import generate_offpath_probes
from d2m.blindspots.repair import (
    TeleaDepthRepairBackend,
    run_decoupled_tier2_repair,
    select_repair_backend,
)
from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.rasterizer import SH_C0, psnr_metric, render_fisheye
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
from d2m.pose.rig import active_circle_mask


def test_telea_backend_preserves_unmasked_pixels_and_auto_selects() -> None:
    rng = np.random.default_rng(0)
    rgb = rng.integers(40, 220, size=(64, 64, 3), dtype=np.uint8)
    hole = np.zeros((64, 64), dtype=bool)
    hole[20:36, 24:40] = True
    rgb_with_hole = rgb.copy()
    rgb_with_hole[hole] = 0

    be = select_repair_backend("telea_depth")
    assert isinstance(be, TeleaDepthRepairBackend)
    be.load()
    repaired = be.repair(rgb_with_hole, hole)
    be.unload()

    # Pixels outside hole_mask must be bit-exact; pixels inside hole_mask must be filled.
    np.testing.assert_array_equal(repaired[~hole], rgb_with_hole[~hole])
    assert float(repaired[hole].mean()) > 40.0

    # Auto mode must return a valid backend without crashing even when diffusers/difix is absent.
    auto_be = select_repair_backend("auto")
    assert auto_be.name in ("telea_depth", "difix")


class _SyntheticHoleDataset:
    """6-keyframe 128x128 dual-fisheye scene with an intentional unobserved region off-path."""

    def __init__(self, n_kf: int = 6, res: int = 128, device: str = "cuda:0") -> None:
        self.device = torch.device(device)
        self.width = res
        self.height = res
        self.scene_scale_m = 4.0
        self.train_kf_positions = list(range(n_kf))
        self.train_views = [(p, lens) for p in self.train_kf_positions for lens in (0, 1)]

        f = res * 0.3
        cx = cy = (res - 1) * 0.5
        K_np = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
        w2c_top = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
        w2c_bot = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
        for p in range(n_kf):
            tx = (p - (n_kf - 1) * 0.5) * 0.35
            w2c_top[p, 0, 3] = -tx
            w2c_bot[p, 1, 1] = -1.0
            w2c_bot[p, 2, 2] = -1.0
            w2c_bot[p, 0, 3] = -tx

        self.cameras = FisheyeCameraSet(
            frame_idx=np.arange(n_kf, dtype=np.int32) * 5,
            w2c_top=w2c_top,
            w2c_bot=w2c_bot,
            K=K_np,
            radial_coeffs=np.zeros((4,), dtype=np.float32),
            width=res,
            height=res,
            fov_valid_frac=0.94,
            enu_origin_m=np.zeros((3,), dtype=np.float64),
        )
        self.K_t = torch.from_numpy(K_np).to(self.device).unsqueeze(0)
        self.rad_t = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        self.mask_t = torch.from_numpy(active_circle_mask(res, res, valid_frac=0.94)).to(self.device, dtype=torch.bool)

        # Partial wall in both +Z and -Z leaving an off-path empty void to trigger Tier-2 repair.
        gen = torch.Generator(device=self.device).manual_seed(77)
        xs = torch.linspace(-1.5, 1.5, 12, device=self.device)
        ys = torch.linspace(-1.5, 1.5, 12, device=self.device)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        top_pts = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full((144,), 2.8, device=self.device)], dim=-1)
        bot_pts = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full((144,), -2.8, device=self.device)], dim=-1)
        gt_means = torch.cat([top_pts, bot_pts], dim=0)
        gt_quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=self.device).expand(len(gt_means), 4).clone()
        gt_scales = torch.full((len(gt_means), 3), 0.22, device=self.device)
        gt_opas = torch.full((len(gt_means),), 0.92, device=self.device)
        gt_rgb = (torch.rand((len(gt_means), 3), generator=gen, device=self.device) * 0.5 + 0.3).clamp(0.0, 1.0)
        gt_sh0 = ((gt_rgb - 0.5) / SH_C0).unsqueeze(1)
        self.sparse_xyz = gt_means[::3].detach().cpu().numpy().astype(np.float32)

        self._samples: dict[tuple[int, int], FisheyeFrameSample] = {}
        with torch.no_grad():
            for p in range(n_kf):
                for lid, vm_np in ((0, w2c_top[p]), (1, w2c_bot[p])):
                    vm = torch.from_numpy(vm_np).to(self.device).unsqueeze(0)
                    rgb, _a, ed, _m = render_fisheye(
                        means=gt_means, quats=gt_quats, scales=gt_scales, opacities=gt_opas,
                        colors=gt_sh0, viewmat=vm, K=self.K_t, width=res, height=res,
                        sh_degree=0, radial_coeffs=self.rad_t, with_ut=False, render_mode="RGB+ED",
                    )
                    d_t = ed.clamp(0.5, 20.0) if ed is not None else torch.full((res, res), 3.0, device=self.device)
                    self._samples[(p, lid)] = FisheyeFrameSample(
                        kf_pos=p, frame_idx=p * 5, lens_id=lid,
                        rgb=rgb.clamp(0.0, 1.0).contiguous(),
                        depth_m=d_t.contiguous(),
                        viewmat=vm, K=self.K_t, radial=self.rad_t, mask=self.mask_t,
                    )

    def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0") -> FisheyeFrameSample:
        return self._samples[(kf_pos, lens_id)]


def _mean_train_psnr(model, ds: _SyntheticHoleDataset) -> float:
    vals: list[float] = []
    with torch.no_grad():
        for kf_pos, lid in ds.train_views[:4]:
            s = ds.get_view(kf_pos, lid)
            rgb, _a, _d, _m = render_fisheye(
                means=model.means, quats=model.activated_quats(), scales=model.activated_scales(),
                opacities=model.activated_opacities(), colors=model.colors_sh(0),
                viewmat=s.viewmat, K=s.K, width=ds.width, height=ds.height,
                sh_degree=0, radial_coeffs=s.radial, with_ut=False, render_mode="RGB+ED",
            )
            vals.append(psnr_metric(rgb.clamp(0.0, 1.0), s.rgb, mask=s.mask))
    return float(np.mean(vals))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Tier-1/Tier-2 VRAM test")
def test_tier1_and_decoupled_tier2_cuda_vram_and_hole_fill(tmp_path: Path) -> None:
    ds = _SyntheticHoleDataset(n_kf=6, res=128, device="cuda:0")
    cfg = TrainConfig.tier1_defaults(
        total_iters=140,
        stage1_iters=40,
        sh_degree=0,
        max_gaussians=8_000,
        max_init_gaussians=2_000,
        seed_stride=12,
        max_new_per_frame=400,
        refine_start_iter=20,
        refine_stop_iter=80,
        refine_every=20,
        reset_every=200,
        vram_limit_mb=5500.0,
        seed=42,
    )
    t1_res = TemporalFisheyeGSTrainer(cfg, device="cuda:0").train(ds)
    assert t1_res.peak_vram_mb < 5500.0
    psnr_before = _mean_train_psnr(t1_res.model, ds)

    probes = generate_offpath_probes(ds.cameras, kf_positions=[1, 3], offsets_m=(2.0, 3.0), max_probes=4)
    grid_path = tmp_path / "tier2_repair_grid.jpg"
    t2_res = run_decoupled_tier2_repair(
        t1_res.model,
        ds,
        probes,
        backend="telea_depth",
        active_sh_degree=0,
        min_hole_frac=0.05,
        max_repair_views=2,
        retrain_iters=60,
        max_seed_per_view=800,
        max_gaussians=12_000,
        vram_limit_mb=5500.0,
        out_grid_path=grid_path,
        device="cuda:0",
        seed=42,
    )

    assert t2_res.backend_used == "telea_depth"
    assert t2_res.views_repaired >= 1
    assert t2_res.peak_vram_mb < 5500.0
    assert (t2_res.mean_hole_after < t2_res.mean_hole_before) or (
        t2_res.mean_alpha_after > t2_res.mean_alpha_before
    )
    assert grid_path.exists()
    img = cv2.imread(str(grid_path), cv2.IMREAD_COLOR)
    assert img is not None and img.shape[1] == 3 * ds.width

    for name, param in t2_res.model.to_param_dict().items():
        assert bool(torch.isfinite(param).all().item()), f"Non-finite parameter after Tier-2: {name}"

    psnr_after = _mean_train_psnr(t2_res.model, ds)
    assert (psnr_before - psnr_after) < 0.5
