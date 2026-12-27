"""Unit tests for M11.P2.1 disk-space preflight guard in JobOrchestrator."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from d2m.api.schemas import JobCreateRequest
from d2m.api.settings import APISettings
from d2m.api.store import JobStore
from d2m.api.worker import JobOrchestrator, check_disk_preflight


def test_check_disk_preflight_abort_below_min(tmp_path: Path) -> None:
    ok, free_gb, msg = check_disk_preflight(tmp_path, min_free_gb=2.0, warn_free_gb=15.0, free_gb_override=1.25)
    assert ok is False
    assert free_gb == pytest.approx(1.25)
    assert msg is not None
    assert "clean_cache.ps1" in msg
    assert "1.25 GB" in msg


def test_check_disk_preflight_warn_between_min_and_warn(tmp_path: Path) -> None:
    ok, free_gb, msg = check_disk_preflight(tmp_path, min_free_gb=2.0, warn_free_gb=15.0, free_gb_override=8.5)
    assert ok is True
    assert free_gb == pytest.approx(8.5)
    assert msg is not None
    assert "Low disk space" in msg


def test_check_disk_preflight_healthy_pass(tmp_path: Path) -> None:
    ok, free_gb, msg = check_disk_preflight(tmp_path, min_free_gb=2.0, warn_free_gb=15.0, free_gb_override=120.0)
    assert ok is True
    assert free_gb == pytest.approx(120.0)
    assert msg is None


def test_check_disk_preflight_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("D2M_MIN_FREE_DISK_GB", "5.0")
    monkeypatch.setenv("D2M_WARN_FREE_DISK_GB", "25.0")
    ok, _, msg = check_disk_preflight(tmp_path, free_gb_override=4.2)
    assert ok is False
    assert msg is not None and "5.0 GB" in msg

    ok2, _, msg2 = check_disk_preflight(tmp_path, free_gb_override=18.0)
    assert ok2 is True
    assert msg2 is not None and "25.0 GB" in msg2


def test_worker_aborts_real_job_on_low_disk_and_bypasses_mock(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    data_dir.mkdir()
    cache_dir.mkdir()
    osv = data_dir / "sample.OSV"
    osv.write_bytes(b"fake")

    cfg = APISettings(
        data_dir=data_dir,
        cache_dir=cache_dir,
        uploads_dir=cache_dir / "uploads",
        jobs_dir=cache_dir / "jobs",
        runs_dir=cache_dir / "runs",
    )
    cfg.ensure_dirs()
    store = JobStore(cfg.jobs_dir)  # type: ignore[arg-type]
    orch = JobOrchestrator(store, cfg, mock_stage_delay_s=0.01)

    with patch("d2m.api.worker.detect_free_disk_gb", return_value=0.8):
        # Real job should abort immediately before running any stage
        req_real = JobCreateRequest(dataset_name="sample.OSV", mock_mode=False)
        real_job = orch.enqueue(req_real, dataset_path=osv)
        orch._execute_job_locked(real_job.job_id)

        done_real = store.get(real_job.job_id)
        assert done_real is not None
        assert done_real.status == "failed"
        assert done_real.error is not None and "Insufficient disk space" in done_real.error
        assert all(st.status == "pending" for st in done_real.stages)

        # Mock job bypasses disk guard cleanly
        req_mock = JobCreateRequest(dataset_name="sample.OSV", mock_mode=True)
        mock_job = orch.enqueue(req_mock)
        orch._execute_job_locked(mock_job.job_id)

        done_mock = store.get(mock_job.job_id)
        assert done_mock is not None
        assert done_mock.status == "completed"
