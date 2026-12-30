"""Unit & API tests for M2.4 V2 auto-tiers, worker flags, and skybox route."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from d2m.api.app import create_app
from d2m.api.schemas import JobCreateRequest
from d2m.api.settings import APISettings
from d2m.api.tiers import NATIVE_MAX_SPLATS, TIERS, resolve_native_params, resolve_ultra_plus_params, resolve_v2_cli_flags
from d2m.api.worker import JobOrchestrator


def test_quick_tier_6gb_vram_budget_and_v2_flags() -> None:
    assert TIERS["quick"].peak_vram_mb_est <= 2000.0
    flags_v2 = resolve_v2_cli_flags("quick", engine_version="v2")
    assert "--strategy" in flags_v2 and "mcmc" in flags_v2
    assert "--skybox" in flags_v2
    assert "--appearance-mode" in flags_v2 and "affine" in flags_v2

    flags_std = resolve_v2_cli_flags("standard", engine_version="v2")
    assert "bilagrid" in flags_std

    flags_up = resolve_v2_cli_flags("ultra_plus", engine_version="v2", use_chunked=True)
    assert "--merge-mode" in flags_up and "neighbor_dedup" in flags_up
    assert "--auto-polish-iters" in flags_up

    assert resolve_v2_cli_flags("ultra_plus", engine_version="v1", use_chunked=True) == []


def test_ultra_plus_params_include_v2_defaults() -> None:
    hero = resolve_ultra_plus_params(25.0)
    long = resolve_ultra_plus_params(120.0)
    for p in (hero, long):
        assert p["strategy"] == "mcmc"
        assert p["skybox"] is True
        assert p["appearance_mode"] == "bilagrid"
        assert p["merge_mode"] == "neighbor_dedup"
        assert p["auto_polish_iters"] is True


def test_worker_builds_v2_and_v1_stage_commands(tmp_path: Path) -> None:
    settings = APISettings(
        cache_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
        uploads_dir=tmp_path / "uploads",
        runs_dir=tmp_path / "runs",
        data_dir=tmp_path / "data",
    )
    app = create_app(settings)
    orch: JobOrchestrator = app.state.orchestrator
    fake_osv = tmp_path / "data" / "clip.OSV"
    fake_osv.parent.mkdir(parents=True, exist_ok=True)
    fake_osv.write_bytes(b"osv")

    req_v2 = JobCreateRequest(dataset_name="clip.OSV", tier="ultra_plus", engine_version="v2")
    job_v2 = orch.enqueue(req_v2, dataset_path=fake_osv)
    ext_v2 = orch._build_stage_command(job_v2, "extract", tmp_path / "e", fake_osv)
    pose_v2 = orch._build_stage_command(job_v2, "pose", tmp_path / "p", fake_osv)
    tr_v2 = orch._build_stage_command(job_v2, "train", tmp_path / "t", fake_osv)
    assert "--hwaccel" in ext_v2
    assert "--dense-landmarks-cap" in pose_v2 and "120000" in pose_v2
    assert "--strategy" in tr_v2 and "--skybox" in tr_v2 and "--save-chunks-dir" in tr_v2

    req_v1 = JobCreateRequest(dataset_name="clip.OSV", tier="standard", engine_version="v1")
    job_v1 = orch.enqueue(req_v1, dataset_path=fake_osv)
    ext_v1 = orch._build_stage_command(job_v1, "extract", tmp_path / "e1", fake_osv)
    tr_v1 = orch._build_stage_command(job_v1, "train", tmp_path / "t1", fake_osv)
    assert "--hwaccel" not in ext_v1
    assert "--skybox" not in tr_v1
    assert "--strategy" not in tr_v1


def _app(tmp_path: Path):
    app = create_app(
        APISettings(
            cache_dir=tmp_path,
            jobs_dir=tmp_path / "jobs",
            uploads_dir=tmp_path / "uploads",
            runs_dir=tmp_path / "runs",
            data_dir=tmp_path / "data",
        )
    )
    osv = tmp_path / "data" / "clip.OSV"
    osv.parent.mkdir(parents=True, exist_ok=True)
    osv.write_bytes(b"osv")
    return app, osv


def _option(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def _nvidia(monkeypatch, present: bool) -> None:
    """The same answer on every computer the tests run on."""
    monkeypatch.setattr("d2m.api.worker.server_draws", lambda: present)
    for module in ("d2m.api.routes_jobs", "d2m.api.tiers"):
        monkeypatch.setattr(f"{module}.vram_snapshot", lambda *_a: {"cuda_available": present, "total_mb": 6144.0 * present})


def test_native_jobs_train_with_the_cpp_engine_on_every_keyframe(tmp_path: Path) -> None:
    app, osv = _app(tmp_path)
    orch: JobOrchestrator = app.state.orchestrator
    req = JobCreateRequest(dataset_name="clip.OSV", tier="standard", engine_version="native", slice_start_s=0, slice_end_s=120)
    job = orch.enqueue(req, dataset_path=osv)
    assert _option(orch._build_stage_command(job, "extract", tmp_path / "e", osv), "--resize") == "3840"
    train = orch._build_stage_command(job, "train", tmp_path / "t", osv)
    assert _option(train, "--engine") == "native"
    assert (_option(train, "--iters"), _option(train, "--max-gaussians"), _option(train, "--work-res")) == ("23500", "1500000", "1024")
    assert "--max-train-kfs" not in train and "--skybox" not in train and "--chunked" not in train

    chosen = JobCreateRequest(dataset_name="clip.OSV", engine_version="native", iters=5000, max_gaussians=600_000, work_res=768)
    job = orch.enqueue(chosen, dataset_path=osv)
    train = orch._build_stage_command(job, "train", tmp_path / "t", osv)
    assert (_option(train, "--iters"), _option(train, "--max-gaussians"), _option(train, "--work-res")) == ("5000", "600000", "768")


def test_native_recipe_grows_with_the_flight_up_to_a_limit() -> None:
    assert resolve_native_params("standard", 30) == resolve_native_params("standard", 120) == (23_500, 1_500_000)
    assert resolve_native_params("standard", 240) == (47_000, 3_000_000)
    assert resolve_native_params("ultra_plus", 3600) == (70_500, NATIVE_MAX_SPLATS)


@pytest.mark.parametrize("extra", [{"camera_mode": "fisheye"}, {"chunked": True}, {"repair_blindspots": True}])
def test_native_jobs_refuse_what_the_engine_cannot_do(extra: dict) -> None:
    with pytest.raises(ValidationError, match="native engine needs"):
        JobCreateRequest(dataset_name="clip.OSV", engine_version="native", **extra)


def test_a_missing_cpp_engine_is_reported_before_the_job_starts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("D2M_NATIVE_BUILD", str(tmp_path / "nothing"))
    _nvidia(monkeypatch, True)
    app, _ = _app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/tiers").json()["native_engine_ready"] is False
        refused = client.post("/api/jobs", json={"dataset_name": "clip.OSV", "engine_version": "native"})
        assert refused.status_code == 409
        assert "build.ps1" in refused.json()["detail"]
        assert client.get("/api/jobs").json() == []


def test_a_failed_collision_grid_only_warns(tmp_path: Path, monkeypatch) -> None:
    app, osv = _app(tmp_path)
    orch: JobOrchestrator = app.state.orchestrator
    job = orch.enqueue(JobCreateRequest(dataset_name="clip.OSV"), dataset_path=osv)
    ran: list[list[str]] = []
    monkeypatch.setattr(orch, "_run_subprocess", lambda _id, cmd: ran.append(cmd) or 3)
    orch._build_collision_grid(job)
    assert ran[0][-3:] == ["build", str(app.state.store.stage_dir(job.job_id, "train")), "--extract-objects"]
    assert "fly through walls" in "\n".join(app.state.store.read_log_tail(job.job_id, 20))


def test_cancelling_after_training_keeps_the_model_and_skips_the_other_extras(tmp_path: Path, monkeypatch) -> None:
    _nvidia(monkeypatch, True)
    app, osv = _app(tmp_path)
    orch: JobOrchestrator = app.state.orchestrator
    job = orch.enqueue(JobCreateRequest(dataset_name="clip.OSV"), dataset_path=osv)
    ran: list[str] = []

    def run(_id: str, cmd: list[str]) -> int:
        if "build" in cmd:
            ran.append("build")
            orch._cancel_requested.add(job.job_id)
        elif "hologram" in cmd:
            ran.append("hologram")
        else:
            ran.append("defog")
        return 0

    monkeypatch.setattr(orch, "_run_subprocess", run)
    orch._add_extras(job)
    assert ran == ["defog", "build"]
    assert "kept" in "\n".join(app.state.store.read_log_tail(job.job_id, 20))


def test_without_nvidia_only_the_walls_are_added(tmp_path: Path, monkeypatch) -> None:
    _nvidia(monkeypatch, False)
    app, osv = _app(tmp_path)
    orch: JobOrchestrator = app.state.orchestrator
    job = orch.enqueue(JobCreateRequest(dataset_name="clip.OSV", engine_version="spirula"), dataset_path=osv)
    ran: list[list[str]] = []
    monkeypatch.setattr(orch, "_run_subprocess", lambda _id, cmd: ran.append(cmd) or 0)
    orch._add_extras(job)
    assert len(ran) == 4
    assert "build" in ran[0] and "--extract-objects" in ran[0]
    assert "hologram" in ran[1]
    assert "tactical-map" in ran[2]
    assert "diorama" in ran[3]
    assert "need an NVIDIA card" in "\n".join(app.state.store.read_log_tail(job.job_id, 20))


def test_spirula_jobs_start_the_spirula_command_on_full_size_photos(tmp_path: Path) -> None:
    app, osv = _app(tmp_path)
    orch: JobOrchestrator = app.state.orchestrator
    req = JobCreateRequest(dataset_name="clip.OSV", engine_version="spirula", spirula_quality="fast", indoor=True)
    job = orch.enqueue(req, dataset_path=osv)
    extract = orch._build_stage_command(job, "extract", tmp_path / "e", osv)
    assert _option(extract, "--resize") == "3840" and "--min-baseline" in extract
    train = orch._build_stage_command(job, "train", tmp_path / "t", osv)
    assert "spirula" in train[0] + " ".join(train[1:3]) and _option(train, "--quality") == "fast"
    assert "--engine" not in train


def test_the_site_offers_what_this_computer_can_run(tmp_path: Path, monkeypatch) -> None:
    from d2m.spirula.hardware import SpirulaCheck

    verdict = SpirulaCheck("unsupported", "no suitable graphics card", True)
    monkeypatch.setattr("d2m.api.routes_jobs.spirula_check", lambda *_a: verdict)
    monkeypatch.setattr("d2m.spirula.hardware.check", lambda *_a: verdict)
    _nvidia(monkeypatch, False)
    app, _ = _app(tmp_path)
    with TestClient(app) as client:
        engines = client.get("/api/tiers").json()["engines"]
        assert engines["nvidia"] is False and engines["native"]["available"] is False
        assert engines["spirula"]["level"] == "unsupported" and engines["spirula"]["levels"]["best"]["image_size"] == 2560
        for engine, reason in (("spirula", "no suitable graphics card"), ("native", "NVIDIA"), ("v2", "NVIDIA")):
            refused = client.post("/api/jobs", json={"dataset_name": "clip.OSV", "engine_version": engine})
            assert refused.status_code == 409 and reason in refused.json()["detail"]
        assert client.get("/api/jobs").json() == []


def test_viewer_skybox_endpoint_serves_png_or_404(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run_sky = runs / "m2_demo_sky"
    run_sky.mkdir(parents=True, exist_ok=True)
    (run_sky / "splat.ply").write_bytes(b"ply\n")
    (run_sky / "skybox_equirect.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    run_plain = runs / "v1_demo"
    run_plain.mkdir(parents=True, exist_ok=True)
    (run_plain / "splat.ply").write_bytes(b"ply\n")

    settings = APISettings(
        cache_dir=tmp_path,
        jobs_dir=tmp_path / "jobs",
        uploads_dir=tmp_path / "uploads",
        runs_dir=runs,
        data_dir=tmp_path / "data",
    )
    app = create_app(settings)
    import time as _t
    from d2m.api.schemas import JobRecord

    now = _t.time()
    app.state.store.save(
        JobRecord(
            job_id="run-m2_demo_sky",
            dataset_name="clip.OSV",
            status="completed",
            progress_pct=100.0,
            created_ts=now,
            updated_ts=now,
            read_only=True,
            source_run_dir=str(run_sky),
            metrics={"scene_path": str(run_sky / "splat.ply")},
        )
    )
    app.state.store.save(
        JobRecord(
            job_id="run-v1_demo",
            dataset_name="clip.OSV",
            status="completed",
            progress_pct=100.0,
            created_ts=now,
            updated_ts=now,
            read_only=True,
            source_run_dir=str(run_plain),
            metrics={"scene_path": str(run_plain / "splat.ply")},
        )
    )
    with TestClient(app) as client:
        r_ok = client.get("/api/viewer/run-m2_demo_sky/skybox")
        assert r_ok.status_code == 200
        assert r_ok.headers["content-type"].startswith("image/png")

        r_404 = client.get("/api/viewer/run-v1_demo/skybox")
        assert r_404.status_code == 404


def test_the_cpp_engine_is_the_default_where_it_can_do_the_job() -> None:
    assert JobCreateRequest(dataset_name="clip.OSV").engine_version == "native"
    assert JobCreateRequest(dataset_name="clip.OSV", chunked=True).engine_version == "v2"
    assert JobCreateRequest(dataset_name="clip.OSV", camera_mode="cubemap").engine_version == "v2"
