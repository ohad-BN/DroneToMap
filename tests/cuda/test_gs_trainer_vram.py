"""L1/L3 tests for StreamingFisheyeDataset LRU/split and TemporalFisheyeGSTrainer CUDA/VRAM (M4.P3)."""
from __future__ import annotations

from pathlib import Path

import cv2  # type: ignore
import numpy as np
import pytest
import torch

from d2m.depth.model import DepthKeyframeEntry, DepthManifest, save_depth_manifest, save_depth_npz
from d2m.gs.dataset import FisheyeFrameSample, StreamingFisheyeDataset
from d2m.gs.rasterizer import SH_C0, render_fisheye
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
from d2m.pose.rig import active_circle_mask
from d2m.pose.schema import (
    LensExtrinsic,
    LensIntrinsics,
    PoseEntry,
    PoseRigManifest,
    save_pose_manifest,
)


def _write_synthetic_disk_dataset(root: Path, n_kf: int = 20, res: int = 64) -> tuple[Path, Path, Path]:
    (root / "front").mkdir(parents=True, exist_ok=True)
    (root / "rear").mkdir(parents=True, exist_ok=True)
    (root / "depth" / "front").mkdir(parents=True, exist_ok=True)
    (root / "depth" / "rear").mkdir(parents=True, exist_ok=True)

    manifest_json = root / "manifest.json"
    manifest_json.write_text("{}", encoding="utf-8")

    frame_idx = np.arange(n_kf, dtype=np.int32) * 5
    w2c_top = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    w2c_bot = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    for i in range(n_kf):
        w2c_top[i, 0, 3] = -0.3 * i
        w2c_bot[i, 0, 3] = -0.3 * i
        w2c_bot[i, 1, 1] = -1.0
        w2c_bot[i, 2, 2] = -1.0

    poses_entries: list[PoseEntry] = []
    depth_entries: list[DepthKeyframeEntry] = []
    for i in range(n_kf):
        fidx = int(frame_idx[i])
        f_rgb = root / "front" / f"frame_{fidx:06d}.jpg"
        r_rgb = root / "rear" / f"frame_{fidx:06d}.jpg"
        img = np.full((res, res, 3), (i * 10) % 255, dtype=np.uint8)
        cv2.imwrite(str(f_rgb), img)
        cv2.imwrite(str(r_rgb), img)

        f_d_rel = f"front/frame_{fidx:06d}.npz"
        r_d_rel = f"rear/frame_{fidx:06d}.npz"
        d_map = np.full((res, res), 2.5, dtype=np.float32)
        save_depth_npz(d_map, root / "depth" / f_d_rel, model_id="synthetic")
        save_depth_npz(d_map, root / "depth" / r_d_rel, model_id="synthetic")

        poses_entries.append(
            PoseEntry(
                frame_idx=fidx,
                t_s=float(i) * 0.25,
                local_pos_m=(0.3 * i, 0.0, 0.0),
                att_wxyz=(1.0, 0.0, 0.0, 0.0),
            )
        )
        depth_entries.append(
            DepthKeyframeEntry(
                frame_idx=fidx,
                t_s=float(i) * 0.25,
                front_rgb_path=str(f_rgb),
                rear_rgb_path=str(r_rgb),
                front_depth_path=f_d_rel,
                rear_depth_path=r_d_rel,
                front_median_rel=2.5,
                rear_median_rel=2.5,
            )
        )

    intr_top = LensIntrinsics(
        lens_id=0, role="top_zenith", width=res, height=res, fov_valid_frac=0.94,
        f=res * 0.3, cx=(res - 1) * 0.5, cy=(res - 1) * 0.5, k1=0.0, k2=0.0,
    )
    intr_bot = LensIntrinsics(
        lens_id=1, role="bottom_nadir", width=res, height=res, fov_valid_frac=0.94,
        f=res * 0.3, cx=(res - 1) * 0.5, cy=(res - 1) * 0.5, k1=0.0, k2=0.0,
    )
    pm = PoseRigManifest(
        source_manifest=str(manifest_json),
        enu_origin_m=(0.0, 0.0, 0.0),
        top_lens=intr_top,
        bottom_lens=intr_bot,
        top_extrinsic=LensExtrinsic(
            lens_id=0, R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ),
        bottom_extrinsic=LensExtrinsic(
            lens_id=1, R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
        ),
        poses=poses_entries,
    )
    poses_json = root / "poses.json"
    save_pose_manifest(pm, poses_json)
    np.savez_compressed(
        root / "cameras.npz",
        frame_idx=frame_idx,
        w2c_top=w2c_top,
        w2c_bot=w2c_bot,
        enu_origin_m=np.zeros(3, dtype=np.float64),
    )

    dm = DepthManifest(
        source_manifest=str(manifest_json),
        model_id="synthetic",
        work_res=res,
        depth_s=0.1,
        peak_vram_mb=0.0,
        entries=depth_entries,
    )
    depth_json = root / "depth" / "depth_manifest.json"
    save_depth_manifest(dm, depth_json)
    return manifest_json, depth_json, poses_json


def test_streaming_dataset_split_and_lru_cap(tmp_path: Path) -> None:
    manifest_json, depth_json, poses_json = _write_synthetic_disk_dataset(tmp_path, n_kf=20, res=64)
    ds = StreamingFisheyeDataset(
        manifest_json,
        depth_json,
        poses_json,
        max_cache_items=4,
        holdout_mod=10,
        holdout_rem=5,
    )

    assert ds.eval_kf_positions == [5, 15]
    assert set(ds.eval_kf_positions).isdisjoint(ds.train_kf_positions)
    assert len(ds.train_kf_positions) == 18
    assert len(ds.train_views) == 36
    assert len(ds.eval_views) == 4

    for idx in range(12):
        sample = ds.get_view(idx, idx % 2, device="cpu")
        assert sample.rgb.shape == (64, 64, 3)
        assert sample.depth_m.shape == (64, 64)
        assert sample.viewmat.shape == (1, 4, 4)
        assert sample.K.shape == (1, 3, 3)
        assert sample.radial.shape == (1, 4)
        assert sample.mask.dtype == torch.bool
        assert float(sample.rgb.min().item()) >= 0.0
        assert float(sample.rgb.max().item()) <= 1.0
        assert ds.cache_size <= 4

    assert ds.cache_size == 4


class _SyntheticCudaDataset:
    """In-memory multi-view consistent 6-keyframe dual-fisheye scene rendered via gsplat."""

    def __init__(self, n_kf: int = 6, res: int = 256, device: str = "cuda:0") -> None:
        self.device = torch.device(device)
        self.res = res
        self.scene_scale_m = 4.0
        self.train_kf_positions = list(range(n_kf))
        self.train_views = [(p, lens) for p in self.train_kf_positions for lens in (0, 1)]

        f = res * 0.3
        cx = cy = (res - 1) * 0.5
        self.K = torch.tensor([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=torch.float32, device=self.device).unsqueeze(0)
        self.radial = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        self.mask = torch.from_numpy(active_circle_mask(res, res, valid_frac=0.94)).to(device=self.device, dtype=torch.bool)

        # Build a clean ground-truth 3D cluster on both +Z (top lens) and -Z (bottom lens).
        gen = torch.Generator(device=self.device).manual_seed(123)
        n_half = 250
        xy_top = (torch.rand((n_half, 2), generator=gen, device=self.device) - 0.5) * 4.0
        z_top = 2.5 + torch.rand((n_half, 1), generator=gen, device=self.device) * 2.0
        xy_bot = (torch.rand((n_half, 2), generator=gen, device=self.device) - 0.5) * 4.0
        z_bot = -(2.5 + torch.rand((n_half, 1), generator=gen, device=self.device) * 2.0)
        gt_means = torch.cat([torch.cat([xy_top, z_top], dim=1), torch.cat([xy_bot, z_bot], dim=1)], dim=0)
        gt_quats = torch.zeros((n_half * 2, 4), device=self.device)
        gt_quats[:, 0] = 1.0
        gt_scales = torch.full((n_half * 2, 3), 0.14, device=self.device)
        gt_opas = torch.full((n_half * 2,), 0.92, device=self.device)
        gt_rgb = torch.cat(
            [
                torch.tensor([0.2, 0.55, 0.9], device=self.device).expand(n_half, 3),
                torch.tensor([0.85, 0.35, 0.2], device=self.device).expand(n_half, 3),
            ],
            dim=0,
        )
        # Mild spatial color variation so photometric gradient is informative.
        gt_rgb = (gt_rgb + 0.15 * torch.rand((n_half * 2, 3), generator=gen, device=self.device)).clamp(0.0, 1.0)
        gt_sh0 = ((gt_rgb - 0.5) / SH_C0).unsqueeze(1)

        self.sparse_xyz = gt_means[::5].detach().cpu().numpy().astype(np.float32)

        self._samples: dict[tuple[int, int], FisheyeFrameSample] = {}
        with torch.no_grad():
            for p in range(n_kf):
                tx = (p - (n_kf - 1) * 0.5) * 0.35
                vm_top = torch.eye(4, device=self.device, dtype=torch.float32)
                vm_top[0, 3] = -tx
                vm_bot = torch.eye(4, device=self.device, dtype=torch.float32)
                vm_bot[1, 1] = -1.0
                vm_bot[2, 2] = -1.0
                vm_bot[0, 3] = -tx

                for lens_id, vm in ((0, vm_top), (1, vm_bot)):
                    rgb, _alpha, edepth, _meta = render_fisheye(
                        means=gt_means,
                        quats=gt_quats,
                        scales=gt_scales,
                        opacities=gt_opas,
                        colors=gt_sh0,
                        viewmat=vm.unsqueeze(0),
                        K=self.K,
                        width=res,
                        height=res,
                        sh_degree=0,
                        radial_coeffs=self.radial,
                        with_ut=False,
                        render_mode="RGB+ED",
                    )
                    depth_m = edepth.clamp(0.5, 20.0) if edepth is not None else torch.full((res, res), 3.5, device=self.device)
                    self._samples[(p, lens_id)] = FisheyeFrameSample(
                        kf_pos=p,
                        frame_idx=p * 5,
                        lens_id=lens_id,
                        rgb=rgb.clamp(0.0, 1.0).contiguous(),
                        depth_m=depth_m.contiguous(),
                        viewmat=vm.unsqueeze(0).contiguous(),
                        K=self.K,
                        radial=self.radial,
                        mask=self.mask,
                    )

    def get_view(self, kf_pos: int, lens_id: int, device: str | torch.device = "cuda:0") -> FisheyeFrameSample:
        return self._samples[(kf_pos, lens_id)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for TemporalFisheyeGSTrainer test")
def test_temporal_trainer_cuda_vram_and_opacity_reset() -> None:
    ds = _SyntheticCudaDataset(n_kf=6, res=256, device="cuda:0")
    cfg = TrainConfig(
        total_iters=260,
        stage1_iters=60,
        sh_degree=1,
        sh_ramp_every=100,
        max_gaussians=12_000,
        max_init_gaussians=4_000,
        seed_stride=12,
        max_new_per_frame=800,
        refine_start_iter=40,
        refine_stop_iter=180,
        refine_every=40,
        reset_every=80,
        vram_limit_mb=5500.0,
        seed=42,
    )
    trainer = TemporalFisheyeGSTrainer(cfg, device="cuda:0")
    result = trainer.train(ds)

    assert result.train_loss_end < result.train_loss_start
    assert result.opacity_resets_fired >= 1
    assert result.peak_vram_mb < 5500.0
    assert 0 < result.final_gaussians <= cfg.max_gaussians
    for name, param in result.model.to_param_dict().items():
        assert bool(torch.isfinite(param).all().item()), f"Non-finite parameter: {name}"
