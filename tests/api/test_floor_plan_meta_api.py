"""API tests for M4.2 GET /api/viewer/{job_id}/floor-plan/meta endpoint."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord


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


@pytest.mark.unit
def test_floor_plan_meta_endpoint(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    run_dir = cfg.runs_dir / "fp_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-fp",
            dataset_name="DJI_test.OSV",
            status="completed",
            progress_pct=100.0,
            created_ts=now,
            updated_ts=now,
            read_only=True,
            source_run_dir=str(run_dir),
            metrics={"scene_path": str(run_dir / "splat.ply")},
        )
    )

    with TestClient(app) as client:
        # Missing floor_plan.json -> clean 404
        r404 = client.get("/api/viewer/run-fp/floor-plan/meta")
        assert r404.status_code == 404

        meta = {
            "origin": [-12.5, 18.25],
            "metres_per_px": 0.02,
            "width": 800,
            "height": 600,
            "floor_z": -1.2,
            "cut_z": 0.7,
            "area_m2": 142.5,
        }
        (run_dir / "floor_plan.json").write_text(json.dumps(meta), encoding="utf-8")

        r200 = client.get("/api/viewer/run-fp/floor-plan/meta")
        assert r200.status_code == 200
        body = r200.json()
        assert body["origin"] == [-12.5, 18.25]
        assert body["metres_per_px"] == pytest.approx(0.02)
        assert body["width"] == 800
        assert body["height"] == 600
        assert body["floor_z"] == pytest.approx(-1.2)
        assert body["cut_z"] == pytest.approx(0.7)
        assert body["area_m2"] == pytest.approx(142.5)

        assert client.get("/api/viewer/..%2Fbad/floor-plan/meta").status_code in (400, 404)
        assert client.get("/api/viewer/unknown/floor-plan/meta").status_code == 404
