"""API tests for M3.4 GET/PUT /api/viewer/{job_id}/course."""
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
def test_course_endpoints_auto_generate_and_put_persist(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    run_dir = cfg.runs_dir / "course_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(
        json.dumps(
            {
                "frames": [
                    {"frame_idx": i, "t_s": float(i), "pos": [0.0, float(i * 3.0), 2.0], "quat_wxyz": [1, 0, 0, 0]}
                    for i in range(12)
                ]
            }
        ),
        encoding="utf-8",
    )

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-course",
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
        r_pg = client.get("/api/viewer/run-course/course?preset=path_gates")
        assert r_pg.status_code == 200
        assert len(r_pg.json()["gates"]) >= 2

        r_hb = client.get("/api/viewer/run-course/course?preset=hover_box")
        assert r_hb.status_code == 200
        assert r_hb.json()["preset"] == "hover_box"
        assert len(r_hb.json()["gates"]) == 1

        r_put = client.put(
            "/api/viewer/run-course/course",
            json={
                "schema_version": "1.0",
                "coordinate_frame": "ENU_right_handed_meters",
                "id": "custom_1",
                "title": "Custom Gate",
                "preset": "custom",
                "hover_dwell_s": 3.0,
                "gates": [
                    {"id": "c1", "label": "FINISH", "pos": [0, 5, 2], "normal": [0, 1, 0], "radius_m": 1.5}
                ],
            },
        )
        assert r_put.status_code == 200
        r_get_c = client.get("/api/viewer/run-course/course?preset=custom")
        assert r_get_c.status_code == 200
        assert r_get_c.json()["id"] == "custom_1"
