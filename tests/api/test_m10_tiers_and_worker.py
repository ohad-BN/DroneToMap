"""Unit tests for Milestone M10.P2: auto-tiering, GET /api/tiers, health fields & worker v2."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobCreateRequest, JobRecord, StageCheckpoint
from d2m.api.store import JobStore
from d2m.api.tiers import (
    TIERS,
    estimate_eta_s,
    estimate_max_train_kfs,
    estimate_ram_mb,
    recommend_tier,
    resolve_job_tier,
    should_use_nvme_cache,
)
from d2m.api.worker import PIPELINE_STAGES, JobOrchestrator


def _make_settings(tmp_path: Path) -> APISettings:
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
    return cfg


def test_recommend_tier_and_nvme_fallback_6gb_vs_8gb() -> None:
    # 6 GB RTX laptop (devenav): 6144 MB VRAM, 8000 MB free RAM -> quick + NVMe fallback
    assert recommend_tier(6144.0, 8000.0) == "quick"
    quick_ram_120 = estimate_ram_mb(TIERS["quick"], 120.0)
    assert should_use_nvme_cache(quick_ram_120, 8000.0) is False  # 1839 <= 2000
    assert should_use_nvme_cache(estimate_ram_mb(TIERS["standard"], 120.0), 8000.0) is True
    assert should_use_nvme_cache(quick_ram_120, 6000.0) is True  # 1839 > 1500

    # 8 GB RTX 4070: 8188 MB VRAM, 40000 MB free RAM -> ultra_plus default + RAM preload
    assert recommend_tier(8188.0, 40_000.0) == "ultra_plus"
    std_ram_120 = estimate_ram_mb(TIERS["standard"], 120.0)
    assert should_use_nvme_cache(std_ram_120, 40_000.0) is False

    # 8 GB RTX with moderate RAM (12 GB) -> standard
    assert recommend_tier(8188.0, 12_000.0) == "standard"

    # Low free RAM forces quick even on 8+ GB GPU
    assert recommend_tier(8188.0, 8000.0) == "quick"

    # Ultra keeps reset_every=3000 + v2-class density
    ultra = TIERS["ultra"]
    assert ultra.m1_resize == 3200
    assert ultra.iters == 25_000
    assert ultra.max_gaussians == 1_200_000
    assert ultra.grow_grad2d == 0.00050
    assert ultra.refine_every == 100
    assert ultra.reset_every == 3000

    eta = estimate_eta_s("standard", 120.0, repair_blindspots=False)
    assert eta["depth_s"] == 0.0
    assert eta["blindspots_s"] == 0.0
    assert eta["total_s"] > 0.0
    assert math.isfinite(eta["total_s"])
    assert estimate_max_train_kfs(TIERS["standard"], 120.0) == 130


def test_health_and_tiers_endpoints_strict_json(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        h_resp = client.get("/api/health")
        t_resp = client.get("/api/tiers")

    assert h_resp.status_code == 200
    h = json.loads(h_resp.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert h["recommended_tier"] in {"quick", "standard", "ultra", "ultra_plus"}
    assert isinstance(h["ram_total_mb"], (int, float))
    assert isinstance(h["ram_avail_mb"], (int, float))
    assert isinstance(h["nvme_cache_free_gb"], (int, float))

    assert t_resp.status_code == 200
    t = json.loads(t_resp.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert t["recommended_tier"] in {"quick", "standard", "ultra", "ultra_plus"}
    assert [tier["id"] for tier in t["tiers"]] == ["quick", "standard", "ultra", "ultra_plus"]
    for tier in t["tiers"]:
        assert tier["reset_every"] == 3000
        assert tier["eta_120s"]["depth_s"] == 0.0
        assert math.isfinite(tier["eta_120s"]["total_s"])


def test_worker_build_stage_commands_single_lens_v2_and_nvme(tmp_path: Path, monkeypatch: Any) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)
    orch = JobOrchestrator(store, cfg)

    req = JobCreateRequest(
        dataset_name="DJI_0006_D.OSV",
        engine_version="v2",
        slice_start_s=0.0,
        slice_end_s=120.0,
        tier="ultra",
        camera_mode="single_lens",
        repair_blindspots=False,
        mock_mode=False,
    )
    job = orch.enqueue(req, dataset_path=tmp_path / "data" / "DJI_0006_D.OSV")
    pose_dir = store.stage_dir(job.job_id, "pose")
    pose_dir.mkdir(parents=True, exist_ok=True)
    mask_path = pose_dir / "drone_mask.npz"
    mask_path.write_bytes(b"mask")

    extract_cmd = orch._build_stage_command(job, "extract", store.stage_dir(job.job_id, "extract"), tmp_path / "data" / "DJI_0006_D.OSV")
    assert "--resize" in extract_cmd and extract_cmd[extract_cmd.index("--resize") + 1] == "3200"

    pose_cmd = orch._build_stage_command(job, "pose", pose_dir, None)
    assert "--work-res" in pose_cmd and pose_cmd[pose_cmd.index("--work-res") + 1] == "1024"

    # Simulate tight RAM (8 GB free) -> auto NVMe fallback triggers for ultra (5.5 GB > 2 GB)
    monkeypatch.setattr("d2m.api.worker.detect_host_ram_mb", lambda: (16_000.0, 8_000.0))
    train_dir = store.stage_dir(job.job_id, "train")
    train_cmd = orch._build_stage_command(job, "train", train_dir, None)

    def _flag_val(cmd: list[str], flag: str) -> str:
        assert flag in cmd, f"Missing {flag} in {cmd}"
        return cmd[cmd.index(flag) + 1]

    assert _flag_val(train_cmd, "--camera-mode") == "single_lens"
    assert _flag_val(train_cmd, "--work-res") == "1024"
    assert _flag_val(train_cmd, "--iters") == "25000"
    assert _flag_val(train_cmd, "--max-gaussians") == "1200000"
    assert _flag_val(train_cmd, "--grow-grad2d") == "0.0005"
    assert _flag_val(train_cmd, "--refine-every") == "100"
    assert _flag_val(train_cmd, "--reset-every") == "3000"
    assert _flag_val(train_cmd, "--drone-mask-path") == str(mask_path)
    assert _flag_val(train_cmd, "--nvme-cache-dir") == str(train_dir / "crop_cache")
    eff_kfs = int(_flag_val(train_cmd, "--max-train-kfs"))
    assert int(_flag_val(train_cmd, "--cache-items")) == max(1024, eff_kfs * 10 + 64)
    assert "--depth" not in train_cmd

    # Plenty of RAM (40 GB free) -> no NVMe fallback
    monkeypatch.setattr("d2m.api.worker.detect_host_ram_mb", lambda: (64_000.0, 40_000.0))
    train_cmd_ram = orch._build_stage_command(job, "train", train_dir, None)
    assert "--nvme-cache-dir" not in train_cmd_ram

    # Explicit nvme_fallback=True overrides generous RAM
    req_force = req.model_copy(update={"nvme_fallback": True})
    job_force = job.model_copy(update={"request": req_force})
    train_cmd_force = orch._build_stage_command(job_force, "train", train_dir, None)
    assert "--nvme-cache-dir" in train_cmd_force

    # Ultra+ Hero (25s) -> 1536px chunked + importance sampling
    req_up_hero = JobCreateRequest(
        dataset_name="DJI_0006_D.OSV",
        engine_version="v2",
        slice_start_s=15.0,
        slice_end_s=40.0,
        tier="ultra_plus",
        camera_mode="single_lens",
    )
    job_up_hero = orch.enqueue(req_up_hero, dataset_path=tmp_path / "data" / "DJI_0006_D.OSV")
    cmd_hero = orch._build_stage_command(job_up_hero, "train", train_dir, None)
    assert _flag_val(cmd_hero, "--work-res") == "1536"
    assert _flag_val(cmd_hero, "--grow-grad2d") == "0.00025"
    assert _flag_val(cmd_hero, "--max-gaussians") == "2200000"
    assert _flag_val(cmd_hero, "--chunk-length-m") == "22.0"
    assert _flag_val(cmd_hero, "--chunk-overlap-kfs") == "4"
    assert "--chunked" in cmd_hero
    assert "--importance-sampling" in cmd_hero

    # Ultra+ Long (60s) -> 1280px chunked + 3.2M cap
    req_up_long = req_up_hero.model_copy(update={"slice_start_s": 0.0, "slice_end_s": 60.0})
    job_up_long = job_up_hero.model_copy(update={"request": req_up_long})
    cmd_long = orch._build_stage_command(job_up_long, "train", train_dir, None)
    assert _flag_val(cmd_long, "--work-res") == "1280"
    assert _flag_val(cmd_long, "--max-gaussians") == "3200000"
    assert _flag_val(cmd_long, "--chunk-length-m") == "25.0"
    assert "--chunked" in cmd_long
    assert "--importance-sampling" in cmd_long


def test_legacy_job_request_and_finalize_metrics(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)
    orch = JobOrchestrator(store, cfg, mock_stage_delay_s=0.02)

    # Legacy payload without tier / camera_mode / iters
    legacy = JobCreateRequest.model_validate(
        {
            "dataset_name": "legacy_clip.OSV",
            "engine_version": "v2",
            "slice_start_s": 10.0,
            "slice_end_s": 40.0,
            "work_res": 768,
            "max_gaussians": 600_000,
            "mock_mode": True,
        }
    )
    assert legacy.camera_mode == "single_lens"
    assert legacy.repair_blindspots is False
    assert resolve_job_tier(legacy).id == "quick"

    # Verify _finalize_metrics propagates M9/M10 pose & train summary fields
    job = JobRecord(
        job_id="job-metrics-check",
        dataset_name="DJI_0006_D.OSV",
        status="running",
        created_ts=time.time(),
        updated_ts=time.time(),
        request=JobCreateRequest(dataset_name="DJI_0006_D.OSV", tier="standard", camera_mode="single_lens"),
        stages=[StageCheckpoint(name=s, status="completed") for s in PIPELINE_STAGES],
    )
    store.save(job)
    pose_dir = store.stage_dir(job.job_id, "pose")
    train_dir = store.stage_dir(job.job_id, "train")
    pose_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    (pose_dir / "poses.json").write_text(
        json.dumps(
            {
                "stats": {
                    "sampson_median_px": 0.2555,
                    "sampson_p90_px": 0.71,
                    "cross_lens_overlap_px": 0.9505,
                }
            }
        ),
        encoding="utf-8",
    )
    (train_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "camera_mode": "single_lens",
                "exp_matched_psnr_db": 23.35,
                "exp_matched_ssim": 0.7357,
            }
        ),
        encoding="utf-8",
    )
    metrics = orch._finalize_metrics(job)
    assert metrics["camera_mode"] == "single_lens"
    assert metrics["tier"] == "standard"
    assert metrics["sampson_median_px"] == 0.2555
    assert metrics["sampson_p90_px"] == 0.71
    assert metrics["cross_lens_overlap_px"] == 0.9505
    assert metrics["exp_matched_psnr_db"] == 23.35
    assert metrics["exp_matched_ssim"] == 0.7357

    # Legacy mock run executes end-to-end cleanly
    orch.start()
    try:
        j = orch.enqueue(legacy)
        done = orch.wait_for_job(j.job_id, timeout=20.0)
        assert done.status == "completed"
        assert done.metrics["camera_mode"] == "single_lens"
        assert done.metrics["tier"] == "quick"
    finally:
        orch.stop()


def test_indoor_jobs_of_the_native_engine_take_more_photos(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)
    orch = JobOrchestrator(store, cfg)
    clip = tmp_path / "data" / "DJI_0006_D.OSV"
    commands = {}
    for indoor in (False, True):
        job = orch.enqueue(JobCreateRequest(dataset_name=clip.name, slice_start_s=0.0, slice_end_s=60.0, indoor=indoor), dataset_path=clip)
        commands[indoor] = orch._build_stage_command(job, "extract", store.stage_dir(job.job_id, "extract"), clip)
    assert "--min-baseline" not in commands[False]
    assert commands[True][-6:] == ["--min-baseline", "0.25", "--min-angle", "8", "--max-gap", "0.5"]
