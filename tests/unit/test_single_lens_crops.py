"""Unit & math tests for Milestone M9.P2: static drone mask & unstitched 10-crop dataset."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from d2m.gs.eval import evaluate_heldout
from d2m.gs.single_lens_crops import (
    CROP_NAMES,
    StreamingSingleLensCropDataset,
    build_single_lens_crop_rotations,
)
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
from d2m.osv.drone_mask import compute_static_drone_masks, load_drone_masks
from d2m.osv.schema import (
    CameraCalibrationInfo,
    HeightDriftNotice,
    KeyframeEntry,
    OSVManifest,
    SourceFileInfo,
    StreamMap,
    save_manifest,
)
from d2m.pose.schema import (
    LensExtrinsic,
    LensIntrinsics,
    PoseEntry,
    PoseRigManifest,
    PoseSolveStats,
    save_pose_manifest,
)


def _write_synth_dual_fisheye(
    root: Path,
    *,
    n_kfs: int = 8,
    raw_res: int = 192,
    stationary: bool = False,
    t_bot_offset: tuple[float, float, float] = (0.0, 0.0, -0.05),
) -> tuple[Path, Path]:
    (root / "front").mkdir(parents=True, exist_ok=True)
    (root / "rear").mkdir(parents=True, exist_ok=True)
    pose_dir = root / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:raw_res, 0:raw_res].astype(np.float32)
    c = (raw_res - 1) * 0.5
    r = np.hypot(xx - c, yy - c) / (raw_res * 0.5)
    # Static fuselage rim blob on r in [0.80, 0.98], bottom right arc
    drone_rim = (r > 0.80) & (xx > c) & (yy > c)
    base_scene = rng.integers(0, 255, size=(raw_res, raw_res, 3), dtype=np.uint8)

    kfs: list[KeyframeEntry] = []
    poses: list[PoseEntry] = []
    w2c_top = []
    w2c_bot = []
    fidxs = []
    for i in range(n_kfs):
        fidx = i + 1
        front_rel = f"front/frame_{fidx:06d}.jpg"
        rear_rel = f"rear/frame_{fidx:06d}.jpg"
        if stationary:
            im_t = base_scene.copy()
            im_b = base_scene.copy()
        else:
            im_t = rng.integers(20, 240, size=(raw_res, raw_res, 3), dtype=np.uint8)
            im_b = rng.integers(20, 240, size=(raw_res, raw_res, 3), dtype=np.uint8)
        im_t[drone_rim] = (90, 90, 95)
        im_b[drone_rim] = (70, 70, 75)
        im_t[r > 0.975] = 0
        im_b[r > 0.975] = 0
        cv2.imwrite(str(root / front_rel), im_t, [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        cv2.imwrite(str(root / rear_rel), im_b, [int(cv2.IMWRITE_JPEG_QUALITY), 98])

        kfs.append(
            KeyframeEntry(
                frame_idx=fidx,
                t_us=i * 500_000,
                t_s=i * 0.5,
                front_path=front_rel,
                rear_path=rear_rel,
                enu_pos_m=(float(i), 0.0, 2.0),
                att_wxyz=(1.0, 0.0, 0.0, 0.0),
                selected=True,
            )
        )
        poses.append(
            PoseEntry(
                frame_idx=fidx,
                t_s=i * 0.5,
                local_pos_m=(float(i), 0.0, 0.0),
                att_wxyz=(1.0, 0.0, 0.0, 0.0),
                reproj_error_px=0.3,
                obs_count=40,
            )
        )
        t = np.eye(4, dtype=np.float32)
        t[0, 3] = -float(i)
        b = np.eye(4, dtype=np.float32)
        b[1, 1] = -1.0
        b[2, 2] = -1.0
        c_bot = np.array([float(i) + t_bot_offset[0], t_bot_offset[1], t_bot_offset[2]], dtype=np.float32)
        b[:3, 3] = -(b[:3, :3] @ c_bot)
        w2c_top.append(t)
        w2c_bot.append(b)
        fidxs.append(fidx)

    manifest = OSVManifest(
        source_files=[
            SourceFileInfo(
                file_name="synth.OSV",
                path="synth.OSV",
                size_bytes=1024,
                duration_s=4.0,
                fps_nominal=30.0,
                frame_count=n_kfs,
            )
        ],
        streams=StreamMap(front_video_idx=0, rear_video_idx=1, cam_meta_idx=2),
        height_drift=HeightDriftNotice(likely_indoor_drift=False, start_end_horiz_m=0.0, start_end_vert_m=0.0),
        calibration=CameraCalibrationInfo(source="uncalibrated", has_factory_calibration=False),
        imu_est_rate_hz=4000.0,
        gps_present=False,
        raw_frame_count=n_kfs,
        vetoed_count=0,
        selected_count=n_kfs,
        keyframes=kfs,
    )
    m_path = save_manifest(manifest, root / "manifest.json")

    f_kb = raw_res * (0.5 / np.radians(95.0))
    cx = (raw_res - 1) * 0.5
    intr_t = LensIntrinsics(lens_id=0, role="top_zenith", width=raw_res, height=raw_res, fov_valid_frac=0.94, f=float(f_kb), cx=float(cx), cy=float(cx), k1=0.0, k2=0.0)
    intr_b = LensIntrinsics(lens_id=1, role="bottom_nadir", width=raw_res, height=raw_res, fov_valid_frac=0.94, f=float(f_kb), cx=float(cx), cy=float(cx), k1=0.0, k2=0.0)
    pm = PoseRigManifest(
        source_manifest=str(m_path),
        enu_origin_m=(0.0, 0.0, 0.0),
        top_lens=intr_t,
        bottom_lens=intr_b,
        top_extrinsic=LensExtrinsic(lens_id=0, R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))),
        bottom_extrinsic=LensExtrinsic(
            lens_id=1,
            R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
            t_cam_in_body_m=t_bot_offset,
        ),
        poses=poses,
        loop_edges=[],
        stats=PoseSolveStats(
            mean_reproj_px=0.3,
            p95_reproj_px=0.6,
            rot_consistency_deg=0.05,
            path_closure_horiz_m=0.0,
            path_closure_vert_m=0.0,
            landmark_count=20,
            track_count=20,
            loop_closures=0,
            elapsed_s=1.0,
            peak_vram_mb=10.0,
        ),
    )
    p_path = save_pose_manifest(pm, pose_dir / "poses.json")
    np.savez_compressed(
        pose_dir / "cameras.npz",
        frame_idx=np.asarray(fidxs, dtype=np.int32),
        w2c_top=np.stack(w2c_top, axis=0),
        w2c_bot=np.stack(w2c_bot, axis=0),
        enu_origin_m=np.zeros(3, dtype=np.float64),
        intrinsics=np.asarray([f_kb, cx, cx, 0.0, 0.0], dtype=np.float64),
    )
    np.savez_compressed(
        pose_dir / "sparse_points.npz",
        xyz=rng.uniform(-2.0, 6.0, size=(40, 3)).astype(np.float32),
        rgb=rng.uniform(0.1, 0.9, size=(40, 3)).astype(np.float32),
    )
    return m_path, p_path


def test_crop_rotations_orthonormal_right_handed() -> None:
    mats = build_single_lens_crop_rotations(tilt_deg=52.0)
    assert mats.shape == (10, 3, 3)
    eye = np.eye(3, dtype=np.float32)
    for i in range(10):
        R = mats[i]
        assert np.allclose(R @ R.T, eye, atol=1e-5)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-5)


def test_drone_mask_detects_static_rim_and_stationary_fallback(tmp_path: Path) -> None:
    m_path, _p_path = _write_synth_dual_fisheye(tmp_path / "moving", n_kfs=10, raw_res=192)
    out_dir = tmp_path / "mask_out"
    res = compute_static_drone_masks(m_path, out_dir=out_dir, sample_count=10, probe_res=192)
    assert (out_dir / "drone_mask.npz").is_file()
    assert (out_dir / "drone_mask_top.png").is_file()
    assert (out_dir / "drone_mask_bot.png").is_file()
    assert res["stats"]["top"]["fallback_bezel_only"] is False
    mt, mb = load_drone_masks(out_dir / "drone_mask.npz")
    # Static fuselage blob in bottom-right rim must be masked (False)
    assert not bool(mt[170, 170])
    assert not bool(mb[170, 170])
    # Center of image must stay valid (True)
    assert bool(mt[96, 96])
    assert bool(mb[96, 96])

    # Stationary clip triggers bezel-only fallback
    m_stat, _ = _write_synth_dual_fisheye(tmp_path / "stat", n_kfs=6, raw_res=128, stationary=True)
    res_s = compute_static_drone_masks(m_stat, sample_count=6, probe_res=128)
    assert res_s["stats"]["top"]["fallback_bezel_only"] is True
    assert bool(res_s["mask_top"][64, 64])


def test_single_lens_isolation_exact_centers_and_ram_nvme_modes(tmp_path: Path) -> None:
    offset = (0.0, 0.0, -0.25)
    m_path, p_path = _write_synth_dual_fisheye(tmp_path / "ds", n_kfs=12, raw_res=192, t_bot_offset=offset)

    ds = StreamingSingleLensCropDataset(
        m_path, None, p_path, work_res=96, max_cache_items=256, use_drone_mask=True, mask_out_dir=tmp_path / "masks"
    )
    assert ds.view_names == CROP_NAMES
    assert len(ds.train_views) == len(ds.train_kf_positions) * 10
    pre = ds.preload_train_views(max_workers=2, max_ram_frac=0.9)
    assert pre["mode"] == "ram"
    assert pre["preloaded"] == len(ds.train_views)

    # Exact camera center isolation (c_top for 0..4, c_bot for 5..9)
    kf = ds.train_kf_positions[0]
    centers_top = []
    centers_bot = []
    for cid in range(10):
        s = ds.get_view(kf, cid, device="cpu")
        R = s.viewmat[0, :3, :3].numpy()
        t = s.viewmat[0, :3, 3].numpy()
        c = -(R.T @ t)
        if cid < 5:
            centers_top.append(c)
        else:
            centers_bot.append(c)
    for c in centers_top:
        assert np.allclose(c, centers_top[0], atol=1e-4)
    for c in centers_bot:
        assert np.allclose(c, centers_bot[0], atol=1e-4)
    assert np.allclose(centers_bot[0] - centers_top[0], np.array(offset), atol=1e-4)

    # Zero cross-lens blending: mutating rear image cannot alter top crops
    top_before = [ds._render_keyframe_crops(kf)[i][1].copy() for i in range(5)]
    rear_p = ds._rgb_paths[kf][1]
    cv2.imwrite(str(rear_p), np.full((192, 192, 3), 250, dtype=np.uint8))
    after_crops = ds._render_keyframe_crops(kf)
    for i in range(5):
        assert np.array_equal(top_before[i], after_crops[i][1])

    # Verify masked crops report all_valid_mask=False and grid writer succeeds
    assert any(not ds._crop_all_valid[cid] for cid in range(10))
    grid_p = ds.save_crop_grid(kf, tmp_path / "crop_grid.jpg")
    assert grid_p.is_file()

    # NVMe fallback path
    nvme_dir = tmp_path / "nvme_cache"
    ds_nvme = StreamingSingleLensCropDataset(
        m_path, None, p_path, work_res=64, max_cache_items=20, use_drone_mask=False, nvme_cache_dir=nvme_dir
    )
    pre_n = ds_nvme.preload_train_views(max_workers=2, max_ram_frac=1e-9)
    assert pre_n["mode"] == "nvme_ring"
    s_n = ds_nvme.get_view(kf, 6, device="cpu")
    assert s_n.rgb.shape == (64, 64, 3)


def test_single_lens_cuda_train_and_masked_eval(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat single_lens check")
    m_path, p_path = _write_synth_dual_fisheye(tmp_path / "cuda_ds", n_kfs=12, raw_res=192)
    ds = StreamingSingleLensCropDataset(
        m_path, None, p_path, work_res=64, max_cache_items=256, use_drone_mask=True
    )
    ds.preload_train_views(max_workers=2, max_ram_frac=0.9)
    _ = ds.get_view(ds.train_kf_positions[0], 0, device="cuda:0")
    buf1 = ds._pinned_rgb_buf
    assert buf1 is not None and buf1.is_pinned()
    _ = ds.get_view(ds.train_kf_positions[0], 5, device="cuda:0")
    assert ds._pinned_rgb_buf is buf1

    cfg = TrainConfig(
        total_iters=15,
        stage1_iters=0,
        max_gaussians=1000,
        init_mode="landmarks",
        sky_shell_points=8,
        refine_start_iter=5,
        refine_every=10,
        reset_every=5000,
        use_selective_adam=True,
        consistent_scene_scale=True,
        rasterize_mode="antialiased",
    )
    res = TemporalFisheyeGSTrainer(cfg, device="cuda:0").train(ds)
    assert np.isfinite(res.train_loss_end)
    comp = tmp_path / "eval_comparison.jpg"
    ev = evaluate_heldout(res.model, ds, out_comparison_path=comp, device="cuda:0")
    assert ev.num_views == len(ds.eval_views)
    assert comp.is_file()
