"""Unit tests for Milestone M9.P1: GPU saturation hotfix, optional depth & M5 overwrite guard."""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from d2m.api.schemas import JobCreateRequest, JobRecord, StageCheckpoint
from d2m.api.settings import APISettings
from d2m.api.store import JobStore
from d2m.api.worker import JobOrchestrator
from d2m.gs.cubemap import StreamingCubemapDataset
from d2m.gs.dataset import StreamingFisheyeDataset
from d2m.gs.init_points import GaussianModel
from d2m.gs.trainer import TemporalFisheyeGSTrainer, TrainConfig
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


def _write_synthetic_dataset(root: Path, n_kfs: int = 4, raw_res: int = 128) -> tuple[Path, Path]:
    (root / "front").mkdir(parents=True, exist_ok=True)
    (root / "rear").mkdir(parents=True, exist_ok=True)
    pose_dir = root / "poses"
    pose_dir.mkdir(parents=True, exist_ok=True)

    kfs: list[KeyframeEntry] = []
    poses: list[PoseEntry] = []
    w2c_top = []
    w2c_bot = []
    fidxs = []
    for i in range(n_kfs):
        fidx = i + 1
        front_rel = f"front/frame_{fidx:06d}.jpg"
        rear_rel = f"rear/frame_{fidx:06d}.jpg"
        img_f = np.full((raw_res, raw_res, 3), 80 + i * 20, dtype=np.uint8)
        img_r = np.full((raw_res, raw_res, 3), 40 + i * 15, dtype=np.uint8)
        cv2.imwrite(str(root / front_rel), img_f)
        cv2.imwrite(str(root / rear_rel), img_r)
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
                reproj_error_px=0.5,
                obs_count=30,
            )
        )
        t = np.eye(4, dtype=np.float32)
        t[0, 3] = -float(i)
        b = np.eye(4, dtype=np.float32)
        b[1, 1] = -1.0
        b[2, 2] = -1.0
        b[0, 3] = -float(i)
        w2c_top.append(t)
        w2c_bot.append(b)
        fidxs.append(fidx)

    manifest = OSVManifest(
        source_files=[
            SourceFileInfo(
                file_name="synth.OSV",
                path="synth.OSV",
                size_bytes=1024,
                duration_s=2.0,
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
        bottom_extrinsic=LensExtrinsic(lens_id=1, R_cam_from_body_3x3=((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))),
        poses=poses,
        loop_edges=[],
        stats=PoseSolveStats(
            mean_reproj_px=0.5,
            p95_reproj_px=0.9,
            rot_consistency_deg=0.1,
            path_closure_horiz_m=0.0,
            path_closure_vert_m=0.0,
            landmark_count=10,
            track_count=10,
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
    rng = np.random.default_rng(0)
    np.savez_compressed(
        pose_dir / "sparse_points.npz",
        xyz=rng.uniform(-2.0, 4.0, size=(32, 3)).astype(np.float32),
        rgb=rng.uniform(0.1, 0.9, size=(32, 3)).astype(np.float32),
    )
    return m_path, p_path


def test_optional_depth_and_cubemap_preload(tmp_path: Path) -> None:
    m_path, p_path = _write_synthetic_dataset(tmp_path, n_kfs=4, raw_res=128)

    fds = StreamingFisheyeDataset(m_path, None, p_path, work_res=64)
    assert fds.depth_manifest is None
    assert fds.depth_scale == 1.0
    sample_f = fds.get_view(0, 0, device="cpu", need_depth=False)
    assert sample_f.rgb.shape == (64, 64, 3)
    assert sample_f.depth_m.numel() == 0
    with pytest.raises(RuntimeError, match="depth_manifest_json"):
        fds.get_view(0, 0, device="cpu", need_depth=True)

    cds = StreamingCubemapDataset(m_path, None, p_path, work_res=64, max_cache_items=64)
    pre = cds.preload_train_views(max_workers=2, max_ram_frac=0.9)
    assert pre["skipped_reason"] is None
    assert pre["preloaded"] == len(cds.train_views)
    assert cds.cache_size == len(cds.train_views)

    s_cpu = cds.get_view(cds.train_kf_positions[0], 0, device="cpu")
    assert s_cpu.rgb.shape == (64, 64, 3)
    assert s_cpu.camera_model == "pinhole"

    if torch.cuda.is_available():
        _ = cds.get_view(cds.train_kf_positions[0], 0, device="cuda:0")
        buf1 = cds._pinned_rgb_buf
        assert buf1 is not None and buf1.is_pinned()
        _ = cds.get_view(cds.train_kf_positions[0], 1, device="cuda:0")
        assert cds._pinned_rgb_buf is buf1


def test_worker_commands_and_non_degrading_m5_guard(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = APISettings(
        repo_root=tmp_path,
        cache_dir=cache_dir,
        data_dir=data_dir,
        uploads_dir=cache_dir / "uploads",
        jobs_dir=cache_dir / "jobs",
        runs_dir=cache_dir / "runs",
    )
    cfg.ensure_dirs()
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)
    orch = JobOrchestrator(store, cfg)

    req = JobCreateRequest(
        dataset_name="flight.OSV",
        engine_version="v2",
        slice_start_s=0.0,
        slice_end_s=120.0,
        work_res=1024,
        max_gaussians=1_200_000,
        repair_blindspots=False,
        repair_backend="none",
        mock_mode=False,
    )
    job = JobRecord(
        job_id="job-m9-p1-check",
        dataset_name="flight.OSV",
        status="running",
        progress_pct=0.0,
        created_ts=1.0,
        updated_ts=1.0,
        request=req,
        stages=[StageCheckpoint(name=s) for s in ("extract", "depth", "pose", "train", "blindspots", "render_bench")],
    )
    store.save(job)

    ext_cmd = orch._build_stage_command(job, "extract", store.stage_dir(job.job_id, "extract"), data_dir / "flight.OSV")
    assert "--resize" in ext_cmd and ext_cmd[ext_cmd.index("--resize") + 1] == "3200"

    pose_cmd = orch._build_stage_command(job, "pose", store.stage_dir(job.job_id, "pose"), data_dir / "flight.OSV")
    assert "--depth" not in pose_cmd

    tr_cmd = orch._build_stage_command(job, "train", store.stage_dir(job.job_id, "train"), data_dir / "flight.OSV")
    assert "--depth" not in tr_cmd
    assert "--preload-cache" in tr_cmd
    kfs = int(tr_cmd[tr_cmd.index("--max-train-kfs") + 1])
    c_items = int(tr_cmd[tr_cmd.index("--cache-items") + 1])
    assert 45 <= kfs <= 190
    assert c_items >= kfs * 10

    # Non-degrading M5 guard: lower PSNR blindspots must NOT replace sharper train scene
    tr_dir = store.stage_dir(job.job_id, "train")
    bs_dir = store.stage_dir(job.job_id, "blindspots")
    tr_dir.mkdir(parents=True, exist_ok=True)
    bs_dir.mkdir(parents=True, exist_ok=True)
    for d, bench_name, psnr in (
        (tr_dir, "train_benchmark.json", 26.5),
        (bs_dir, "m5_benchmark.json", 21.3),
    ):
        (d / "splat.ply").write_text("ply\n", encoding="utf-8")
        (d / "path.json").write_text("{}", encoding="utf-8")
        (d / bench_name).write_text(json.dumps({"quality": {"psnr_onpath_db": psnr}}), encoding="utf-8")
    assert orch._active_scene_dir(job) == tr_dir

    # When M5 actually improves PSNR, it is allowed
    (bs_dir / "m5_benchmark.json").write_text(json.dumps({"quality": {"psnr_onpath_db": 27.1}}), encoding="utf-8")
    assert orch._active_scene_dir(job) == bs_dir


@pytest.mark.cuda  # checks the gsplat that setup_env.ps1 installs and patches, on machines that train
def test_gsplat_opacity_reset_patch_present() -> None:
    from gsplat.strategy.default import DefaultStrategy

    src = inspect.getsource(DefaultStrategy.step_post_backward)
    assert "0 & step > 0" not in src


def test_trainer_async_metrics_flag_runs_cleanly(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat trainer check")
    m_path, p_path = _write_synthetic_dataset(tmp_path, n_kfs=4, raw_res=128)
    cds = StreamingCubemapDataset(m_path, None, p_path, work_res=64, max_cache_items=64)
    cds.preload_train_views(max_workers=2, max_ram_frac=0.9)
    cfg = TrainConfig(
        total_iters=20,
        stage1_iters=0,
        max_gaussians=2000,
        init_mode="landmarks",
        sky_shell_points=10,
        refine_start_iter=5,
        refine_every=10,
        reset_every=5000,
        use_selective_adam=True,
        consistent_scene_scale=True,
        rasterize_mode="antialiased",
    )
    res = TemporalFisheyeGSTrainer(cfg, device="cuda:0").train(cds)
    assert isinstance(res.model, GaussianModel)
    assert np.isfinite(res.train_loss_start)
    assert np.isfinite(res.train_loss_end)
