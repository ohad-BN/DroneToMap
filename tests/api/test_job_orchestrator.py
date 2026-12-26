"""Unit and concurrency tests for M7.P2 JobStore and single-GPU JobOrchestrator."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from d2m.api.schemas import JobCreateRequest, JobRecord, StageCheckpoint
from d2m.api.settings import APISettings
from d2m.api.store import JobStore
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


def test_job_store_atomic_persistence_and_restart_recovery(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    store = JobStore(jobs_dir)
    now = time.time()
    rec = JobRecord(
        job_id="job-recover-1",
        dataset_name="flight.OSV",
        status="running",
        current_stage="train",
        progress_pct=50.0,
        created_ts=now,
        updated_ts=now,
        started_ts=now,
        stages=[
            StageCheckpoint(name="extract", status="completed"),
            StageCheckpoint(name="train", status="running"),
        ],
    )
    store.save(rec)
    assert (jobs_dir / "job-recover-1" / "job.json").is_file()
    assert list((jobs_dir / "job-recover-1").glob("*.tmp")) == []

    # Simulate fresh process startup after crash
    reloaded = JobStore(jobs_dir)
    got = reloaded.get("job-recover-1")
    assert got is not None
    assert got.status == "failed"
    assert got.error is not None and "restart" in got.error.lower()
    assert got.stages[0].status == "completed"
    assert got.stages[1].status == "failed"


def test_import_existing_runs_both_layouts_and_idempotency(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    m5_dir = runs_dir / "m5_run"
    m6_dir = runs_dir / "m6_run"
    bad_dir = runs_dir / "incomplete_run"
    m5_dir.mkdir(parents=True)
    m6_dir.mkdir(parents=True)
    bad_dir.mkdir(parents=True)

    # Direct scene run (M5 layout)
    (m5_dir / "splat.ply").write_text("ply\n", encoding="utf-8")
    (m5_dir / "scene.splat").write_bytes(b"SPLAT")
    (m5_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    (m5_dir / "m5_benchmark.json").write_text(
        json.dumps(
            {
                "dataset": "DJI_0005_D.OSV",
                "peak_vram_mb": 893.85,
                "gaussian_count": 425510,
                "quality": {"psnr_onpath_db": 22.47},
                "stage_times": {"total_s": 499.9},
            }
        ),
        encoding="utf-8",
    )

    # Indirect M6 render report run referencing m5_run/splat.ply & path.json
    (m6_dir / "m6_render_report.json").write_text(
        json.dumps(
            {
                "scene_path": str((m5_dir / "splat.ply").resolve()),
                "path_json": str((m5_dir / "path.json").resolve()),
                "gaussian_count": 425510,
                "peak_vram_mb": 323.29,
                "resolutions": {
                    "1920x1080": {"balanced": {"fps_median": 278.22}}
                },
            }
        ),
        encoding="utf-8",
    )
    (m6_dir / "m6_benchmark.json").write_text(
        json.dumps(
            {
                "dataset": "DJI_0005_D.OSV",
                "peak_vram_mb": 323.29,
                "render": {"fps_median": 278.22},
            }
        ),
        encoding="utf-8",
    )

    # Incomplete run (missing path.json) should be ignored
    (bad_dir / "splat.ply").write_text("ply\n", encoding="utf-8")

    store = JobStore(tmp_path / "jobs")
    first = store.import_existing_runs(runs_dir)
    assert {r.job_id for r in first} == {"run-m5_run", "run-m6_run"}

    second = store.import_existing_runs(runs_dir)
    assert second == []
    assert len(store.list_jobs()) == 2

    m5 = store.get("run-m5_run")
    m6 = store.get("run-m6_run")
    assert m5 is not None and m5.read_only is True and m5.status == "completed"
    assert m5.metrics["psnr_onpath_db"] == 22.47
    assert m5.metrics["scene_path"] == str((m5_dir / "splat.ply").resolve())
    assert m5.metrics["splat_path"] == str((m5_dir / "scene.splat").resolve())
    assert m6 is not None and m6.read_only is True
    assert m6.metrics["fps_median"] == 278.22
    assert m6.metrics["scene_path"] == str((m5_dir / "splat.ply").resolve())
    assert m6.metrics["benchmark_json"] == str((m6_dir / "m6_benchmark.json").resolve())


def test_mock_job_full_lifecycle_and_blindspot_skip(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)

    yield_calls: list[float] = []
    owner_events: list[str | None] = []
    orch = JobOrchestrator(
        store,
        cfg,
        before_gpu_acquire=lambda: yield_calls.append(time.monotonic()),
        on_gpu_owner_change=lambda owner: owner_events.append(owner),
        mock_stage_delay_s=0.04,
    )
    orch.start()
    try:
        j1 = orch.enqueue(
            JobCreateRequest(
                dataset_name="demo.OSV",
                repair_blindspots=True,
                repair_backend="telea_depth",
                mock_mode=True,
            )
        )
        done1 = orch.wait_for_job(j1.job_id, timeout=20.0)
        assert done1.status == "completed"
        assert done1.progress_pct == 100.0
        assert [s.name for s in done1.stages] == list(PIPELINE_STAGES)
        assert all(s.status == "completed" for s in done1.stages)
        assert Path(done1.metrics["scene_path"]).is_file()
        assert Path(done1.metrics["path_json"]).is_file()
        assert Path(done1.metrics["benchmark_json"]).name == "m6_benchmark.json"
        assert len(store.read_log_tail(j1.job_id, lines=50)) >= 12
        assert owner_events[0] == f"job:{j1.job_id}"
        assert owner_events[-1] is None
        assert len(yield_calls) == 1

        j2 = orch.enqueue(
            JobCreateRequest(
                dataset_name="demo_no_bs.OSV",
                repair_blindspots=False,
                mock_mode=True,
            )
        )
        done2 = orch.wait_for_job(j2.job_id, timeout=20.0)
        assert done2.status == "completed"
        bs_stage = next(s for s in done2.stages if s.name == "blindspots")
        assert bs_stage.status == "skipped"
        assert orch.active_gpu_owner is None
    finally:
        orch.stop()


def test_two_concurrent_jobs_execute_strictly_sequentially(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)

    lock = threading.Lock()
    active_count = 0
    max_concurrent = 0

    def _on_owner(owner: str | None) -> None:
        nonlocal active_count, max_concurrent
        with lock:
            if owner is not None:
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            else:
                active_count -= 1

    orch = JobOrchestrator(
        store,
        cfg,
        on_gpu_owner_change=_on_owner,
        mock_stage_delay_s=0.06,
    )
    orch.start()
    try:
        j1 = orch.enqueue(JobCreateRequest(dataset_name="clip1.OSV", mock_mode=True))
        j2 = orch.enqueue(JobCreateRequest(dataset_name="clip2.OSV", mock_mode=True))
        r1 = orch.wait_for_job(j1.job_id, timeout=30.0)
        r2 = orch.wait_for_job(j2.job_id, timeout=30.0)
    finally:
        orch.stop()

    assert r1.status == "completed"
    assert r2.status == "completed"
    assert max_concurrent == 1
    assert r1.started_ts is not None and r1.finished_ts is not None
    assert r2.started_ts is not None and r2.finished_ts is not None
    ordered = sorted((r1, r2), key=lambda r: r.started_ts or 0.0)
    assert (ordered[1].started_ts or 0.0) >= (ordered[0].finished_ts or 0.0)


def test_cancel_mid_run_and_resume_skips_completed_stages(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.jobs_dir is not None
    store = JobStore(cfg.jobs_dir)

    # Read-only imported run rejects cancel/resume
    ro = JobRecord(
        job_id="run-ro_demo",
        dataset_name="ro.OSV",
        status="completed",
        progress_pct=100.0,
        created_ts=time.time(),
        updated_ts=time.time(),
        read_only=True,
    )
    store.save(ro)

    orch = JobOrchestrator(store, cfg, mock_stage_delay_s=0.35)
    orch.start()
    try:
        with pytest.raises(ValueError):
            orch.cancel("run-ro_demo")
        with pytest.raises(ValueError):
            orch.resume("run-ro_demo")

        job = orch.enqueue(JobCreateRequest(dataset_name="cancel_me.OSV", mock_mode=True))

        # Wait until extract has completed and a later stage is running
        deadline = time.monotonic() + 15.0
        extract_finished_ts: float | None = None
        while time.monotonic() < deadline:
            snap = store.get(job.job_id)
            assert snap is not None
            extract_st = next(s for s in snap.stages if s.name == "extract")
            if extract_st.status == "completed" and snap.current_stage in {"depth", "pose"}:
                extract_finished_ts = extract_st.finished_ts
                break
            time.sleep(0.02)
        assert extract_finished_ts is not None, "Expected extract to complete before cancel"

        orch.cancel(job.job_id)
        cancelled = orch.wait_for_job(job.job_id, timeout=15.0)
        assert cancelled.status == "cancelled"
        assert orch.active_gpu_owner is None

        # Speed up remaining stages for resume verification
        orch.mock_stage_delay_s = 0.04
        orch.resume(job.job_id)
        resumed = orch.wait_for_job(job.job_id, timeout=20.0)
        assert resumed.status == "completed"
        assert resumed.progress_pct == 100.0
        extract_after = next(s for s in resumed.stages if s.name == "extract")
        assert extract_after.finished_ts == extract_finished_ts

        logs = "\n".join(store.read_log_tail(job.job_id, lines=200))
        assert "[resume] Skipping completed stage 'extract'" in logs
    finally:
        orch.stop()
