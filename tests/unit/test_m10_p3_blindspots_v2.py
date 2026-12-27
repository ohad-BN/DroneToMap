"""Unit tests for Milestone M10.P3: pinhole 90-deg probes, depth-optional repair & non-degrading M5 v2."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from d2m.api.schemas import JobCreateRequest, JobRecord, StageCheckpoint
from d2m.api.settings import APISettings
from d2m.api.store import JobStore
from d2m.api.worker import PIPELINE_STAGES, JobOrchestrator
from d2m.blindspots.probes import (
    detect_blindspots,
    generate_offpath_probes,
)
from d2m.blindspots.repair import _unproject_pinhole_to_world, run_decoupled_tier2_repair
from d2m.cli.blindspots import build_parser, cmd_refine, evaluate_non_degrading_guard
from d2m.gs.camera import FisheyeCameraSet
from d2m.gs.dataset import FisheyeFrameSample
from d2m.gs.init_points import GaussianModel, rgb_to_sh0


def _make_cameras(n_kf: int = 4, res: int = 64) -> FisheyeCameraSet:
    w2c_top = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    w2c_bot = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_kf, axis=0)
    for i in range(n_kf):
        w2c_top[i, 0, 3] = -float(i) * 0.6
        w2c_bot[i, 0, 3] = -float(i) * 0.6
        w2c_bot[i, 1, 1] = -1.0
        w2c_bot[i, 2, 2] = -1.0
    K = np.array(
        [[res * 0.3, 0.0, (res - 1) * 0.5], [0.0, res * 0.3, (res - 1) * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    return FisheyeCameraSet(
        frame_idx=np.arange(n_kf, dtype=np.int32) * 5,
        w2c_top=w2c_top,
        w2c_bot=w2c_bot,
        K=K,
        radial_coeffs=np.zeros((4,), dtype=np.float32),
        width=res,
        height=res,
        fov_valid_frac=0.94,
        enu_origin_m=np.zeros((3,), dtype=np.float64),
    )


def _make_tiny_model(device: str = "cuda:0") -> GaussianModel:
    dev = torch.device(device)
    xs = torch.linspace(-2.5, -0.3, 8, device=dev)
    ys = torch.linspace(-1.5, 1.5, 8, device=dev)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    means = torch.stack([xx.reshape(-1), yy.reshape(-1), torch.full((64,), 2.2, device=dev)], dim=-1)
    n = len(means)
    return GaussianModel(
        means=means,
        quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).expand(n, 4).clone(),
        scales_log=torch.log(torch.full((n, 3), 0.25, device=dev)),
        opacities_logit=torch.full((n,), 4.0, device=dev),
        sh0=rgb_to_sh0(torch.full((n, 3), 0.65, device=dev)),
        shN=torch.zeros((n, 0, 3), device=dev),
        sh_degree=0,
    )


class _DummyPinholeDataset:
    def __init__(self, cams: FisheyeCameraSet, size: int = 64) -> None:
        self.cameras = cams
        self.width = size
        self.height = size
        self.camera_model = "pinhole"
        self.scene_scale_m = 4.0
        self.camera_radius_m = 4.0
        self.train_kf_positions = [0, 1]
        self.train_views = [(0, 0), (1, 0)]
        self.eval_views = [(0, 0)]
        f = float(size) * 0.5
        c = (float(size) - 1.0) * 0.5
        self._K = np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=np.float32)

    def get_view(self, kf_pos: int, view_id: int, device: str | torch.device = "cuda:0", **_: Any) -> FisheyeFrameSample:
        dev = torch.device(device)
        return FisheyeFrameSample(
            kf_pos=kf_pos,
            frame_idx=int(self.cameras.frame_idx[kf_pos]),
            lens_id=view_id,
            rgb=torch.full((self.height, self.width, 3), 0.6, device=dev),
            depth_m=torch.zeros((0,), dtype=torch.float32, device=dev),
            viewmat=torch.from_numpy(self.cameras.w2c_top[kf_pos]).to(dev).unsqueeze(0),
            K=torch.from_numpy(self._K).to(dev).unsqueeze(0),
            radial=torch.zeros((1, 4), dtype=torch.float32, device=dev),
            mask=torch.ones((self.height, self.width), dtype=torch.bool, device=dev),
            camera_model="pinhole",
            all_valid_mask=True,
        )


def test_evaluate_non_degrading_guard_logic() -> None:
    base = {"onpath_psnr_db": 24.0, "blindspots": {"mean_hole_fraction": 0.030}}
    good = {"onpath_psnr_db": 23.97, "blindspots": {"mean_hole_fraction": 0.020}}
    bad_psnr = {"onpath_psnr_db": 23.90, "blindspots": {"mean_hole_fraction": 0.015}}
    bad_hole = {"onpath_psnr_db": 24.20, "blindspots": {"mean_hole_fraction": 0.035}}

    ok, reason = evaluate_non_degrading_guard(base, good)
    assert ok is True and reason == "accepted_repair"

    ok, reason = evaluate_non_degrading_guard(base, bad_psnr)
    assert ok is False and "psnr_regressed" in reason

    ok, reason = evaluate_non_degrading_guard(base, bad_hole)
    assert ok is False and "holes_increased" in reason


def test_pinhole_probe_and_depth_optional_repair() -> None:
    cams = _make_cameras(n_kf=4, res=64)
    probes = generate_offpath_probes(
        cams,
        offsets_m=(0.75, 1.5),
        max_probes=4,
        camera_model="pinhole",
        width=64,
        height=64,
        fov_deg=90.0,
    )
    assert len(probes) == 4
    for p in probes:
        assert p.camera_model == "pinhole"
        assert p.K[0, 0] == pytest.approx(32.0, abs=1e-4)
        assert np.allclose(p.radial, 0.0)
        R = p.viewmat[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-5)
        assert np.all(np.isfinite(p.viewmat))

    # Pinhole z-depth unprojection exact check (center pixel at depth 5m -> (0,0,5))
    rgb_u8 = np.full((64, 64, 3), 128, dtype=np.uint8)
    depth_m = np.full((64, 64), 5.0, dtype=np.float32)
    mask = np.zeros((64, 64), dtype=bool)
    mask[32, 32] = True
    K = np.array([[32.0, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    xyz, rgb_out, sc_out = _unproject_pinhole_to_world(
        rgb_u8, depth_m, np.eye(4, dtype=np.float32), K, mask, stride=1, device=torch.device("cpu")
    )
    assert xyz.shape == (1, 3)
    assert torch.allclose(xyz[0], torch.tensor([0.0, 0.0, 5.0]), atol=1e-5)
    assert torch.all(torch.isfinite(rgb_out)) and torch.all(torch.isfinite(sc_out))

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for gsplat pinhole probe/repair test")

    ds = _DummyPinholeDataset(cams, size=64)
    model = _make_tiny_model("cuda:0")
    mask_full = np.ones((64, 64), dtype=bool)
    bs = detect_blindspots(model, probes, 64, 64, mask_full, camera_model="pinhole", device="cuda:0")
    assert bs["num_probes"] == 4
    assert math.isfinite(bs["mean_hole_fraction"])

    t2 = run_decoupled_tier2_repair(
        model,
        ds,
        probes,
        backend="telea_depth",
        active_sh_degree=0,
        max_repair_views=2,
        retrain_iters=5,
        max_gaussians=10_000,
        device="cuda:0",
    )
    assert t2.backend_used == "telea_depth"
    assert t2.peak_vram_mb < 2500.0
    assert math.isfinite(t2.mean_hole_after)


def test_cli_fast_skip_and_kept_base_revert(tmp_path: Path, monkeypatch: Any) -> None:
    parser = build_parser()
    args_def = parser.parse_args(
        ["refine", "m.json", "--poses", "p.json", "--out", str(tmp_path / "o"), "--base-run", str(tmp_path / "b")]
    )
    assert args_def.depth is None
    assert args_def.camera_mode == "single_lens"
    assert args_def.hole_trigger == pytest.approx(0.015)

    # Create mock base run artifacts
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    base_ply_bytes = b"ply\nBASE_EXACT_BYTES\n"
    (base_dir / "splat.ply").write_bytes(base_ply_bytes)
    (base_dir / "scene.splat").write_bytes(b"BASE_SPLAT")
    (base_dir / "path.json").write_text(json.dumps({"frame_count": 3, "frames": []}), encoding="utf-8")

    cams = _make_cameras(n_kf=2, res=32)
    dummy_ds = _DummyPinholeDataset(cams, size=32)
    dummy_model = _make_tiny_model("cpu")

    class _DummyM1:
        source_files: list[Any] = []
        slice_start_s = 0.0
        slice_end_s = 10.0

    class _DummyStats:
        peak_vram_mb = 0.0
        elapsed_s = 1.0
        path_closure_horiz_m = 0.0
        path_closure_vert_m = 0.0
        rot_consistency_deg = 0.0
        mean_reproj_px = 0.2

    class _DummyPM:
        poses = [1, 2]
        stats = _DummyStats()

    monkeypatch.setattr("d2m.cli.blindspots.load_manifest", lambda _p: _DummyM1())
    monkeypatch.setattr("d2m.cli.blindspots.load_pose_manifest", lambda _p: _DummyPM())
    monkeypatch.setattr("d2m.cli.blindspots._build_dataset", lambda *a, **kw: dummy_ds)
    monkeypatch.setattr("d2m.cli.blindspots.load_ply_to_gaussian_model", lambda *a, **kw: dummy_model)

    # Case 1: hole_fraction (0.005) < trigger (0.015) -> skipped_low_holes
    out_skip = tmp_path / "out_skip"
    monkeypatch.setattr(
        "d2m.cli.blindspots._eval_arm",
        lambda *_a, **_kw: {
            "gaussian_count": dummy_model.num_gaussians,
            "onpath_psnr_db": 25.0,
            "onpath_ssim": 0.75,
            "onpath_psnr_exp_matched_db": 25.5,
            "onpath_ssim_exp_matched": 0.77,
            "onpath_min_psnr_db": 24.0,
            "onpath_max_psnr_db": 26.0,
            "psnr_offpath_1_4m_db": None,
            "distance_bins": {},
            "blindspots": {"mean_hole_fraction": 0.005, "num_probes": 4},
            "visdom_audit": {"pruned_low_vis": 0},
            "eval_summary": {},
        },
    )
    rc = cmd_refine(
        parser.parse_args(
            [
                "refine",
                str(tmp_path / "m.json"),
                "--poses",
                str(tmp_path / "p.json"),
                "--out",
                str(out_skip),
                "--base-run",
                str(base_dir),
                "--repair-blindspots",
                "--hole-trigger",
                "0.015",
                "--device",
                "cpu",
            ]
        )
    )
    assert rc == 0
    ab_skip = json.loads((out_skip / "m5_ab_report.json").read_text(encoding="utf-8"))
    assert ab_skip["decision"] == "skipped_low_holes"
    assert (out_skip / "splat.ply").read_bytes() == base_ply_bytes

    # Case 2: high holes, but repair drops PSNR by 0.2 dB -> kept_base revert
    out_rev = tmp_path / "out_rev"
    calls = {"n": 0}

    def _eval_arm_regress(*_a: Any, **_kw: Any) -> dict[str, Any]:
        calls["n"] += 1
        psnr = 25.0 if calls["n"] == 1 else 24.8
        hole = 0.05 if calls["n"] == 1 else 0.02
        return {
            "gaussian_count": dummy_model.num_gaussians,
            "onpath_psnr_db": psnr,
            "onpath_ssim": 0.75,
            "onpath_psnr_exp_matched_db": psnr + 0.5,
            "onpath_ssim_exp_matched": 0.77,
            "onpath_min_psnr_db": 24.0,
            "onpath_max_psnr_db": 26.0,
            "psnr_offpath_1_4m_db": None,
            "distance_bins": {},
            "blindspots": {"mean_hole_fraction": hole, "num_probes": 4},
            "visdom_audit": {"pruned_low_vis": 0},
            "eval_summary": {},
        }

    class _FakeT2:
        model = dummy_model
        backend_used = "telea_depth"
        views_repaired = 2
        seeded_hole_gaussians = 10
        retrain_iters = 5
        mean_hole_before = 0.05
        mean_hole_after = 0.02
        mean_alpha_before = 0.9
        mean_alpha_after = 0.95
        stage_a_vram_mb = 10.0
        stage_b_vram_mb = 0.0
        stage_c_vram_mb = 10.0
        peak_vram_mb = 10.0
        elapsed_s = 0.1
        grid_path = None

    monkeypatch.setattr("d2m.cli.blindspots._eval_arm", _eval_arm_regress)
    monkeypatch.setattr("d2m.cli.blindspots.run_decoupled_tier2_repair", lambda *a, **kw: _FakeT2())
    rc2 = cmd_refine(
        parser.parse_args(
            [
                "refine",
                str(tmp_path / "m.json"),
                "--poses",
                str(tmp_path / "p.json"),
                "--out",
                str(out_rev),
                "--base-run",
                str(base_dir),
                "--repair-blindspots",
                "--hole-trigger",
                "0.015",
                "--device",
                "cpu",
            ]
        )
    )
    assert rc2 == 0
    ab_rev = json.loads((out_rev / "m5_ab_report.json").read_text(encoding="utf-8"))
    assert ab_rev["decision"] == "kept_base"
    assert "psnr_regressed" in ab_rev["guard_reason"]
    assert (out_rev / "splat.ply").read_bytes() == base_ply_bytes


def test_worker_blindspots_command_single_lens_no_depth(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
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
        dataset_name="clip.OSV",
        tier="standard",
        camera_mode="single_lens",
        repair_blindspots=True,
        repair_backend="telea_depth",
    )
    job = JobRecord(
        job_id="job-bs-v2",
        dataset_name="clip.OSV",
        status="running",
        created_ts=1.0,
        updated_ts=1.0,
        request=req,
        stages=[StageCheckpoint(name=s) for s in PIPELINE_STAGES],
    )
    store.save(job)
    pose_dir = store.stage_dir(job.job_id, "pose")
    pose_dir.mkdir(parents=True, exist_ok=True)
    mask_path = pose_dir / "drone_mask.npz"
    mask_path.write_bytes(b"mask")

    cmd = orch._build_stage_command(job, "blindspots", store.stage_dir(job.job_id, "blindspots"), data_dir / "clip.OSV")
    assert cmd[cmd.index("--camera-mode") + 1] == "single_lens"
    assert cmd[cmd.index("--drone-mask-path") + 1] == str(mask_path)
    assert cmd[cmd.index("--hole-trigger") + 1] == "0.015"
    assert "--depth" not in cmd
