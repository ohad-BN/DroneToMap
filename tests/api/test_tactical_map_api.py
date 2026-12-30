"""API tests for M4.9 GET /api/viewer/{job_id}/tactical-map and bundle flag."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.collision.tactical_map import TACTICAL_MAP_FILE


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
def test_tactical_map_endpoint(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    run_dir = cfg.runs_dir / "tac_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-tac",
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
        assert client.get("/api/viewer/run-tac/tactical-map").status_code == 404
        assert client.get("/api/viewer/run-tac/bundle").json()["has_tactical_map"] is False

        payload = {
            "schema_version": "1.0",
            "coordinate_frame": "ENU_right_handed_meters",
            "palette": "teal_charcoal_white_v1",
            "semantic_ai": "none",
            "bounds": {"min_x": -10.0, "max_x": 10.0, "min_y": -10.0, "max_y": 10.0},
            "floors": [
                {
                    "index": 0,
                    "label": "F1",
                    "floor_z": 0.0,
                    "ceil_z": 3.0,
                    "slice_z_min": 1.35,
                    "slice_z_max": 1.95,
                    "seen_polys": [],
                    "indoor_polys": [],
                    "wall_polys": [],
                    "wall_segments": [],
                    "doors": [],
                    "poles": [{"x": 1.0, "y": 2.0, "r": 0.3, "source": "geom"}],
                    "trees": [],
                    "cars": [],
                    "stats": {"wall_polys": 0, "doors": 0, "poles": 1, "trees": 0, "cars": 0, "suppressed_clutter_cells": 0},
                }
            ],
        }
        (run_dir / TACTICAL_MAP_FILE).write_text(json.dumps(payload), encoding="utf-8")

        r200 = client.get("/api/viewer/run-tac/tactical-map")
        assert r200.status_code == 200
        body = r200.json()
        assert body["palette"] == "teal_charcoal_white_v1"
        assert body["floors"][0]["poles"][0]["r"] == pytest.approx(0.3)
        assert client.get("/api/viewer/run-tac/bundle").json()["has_tactical_map"] is True
        assert client.get("/api/viewer/..%2Fbad/tactical-map").status_code in (400, 404)
        assert client.get("/api/viewer/unknown/tactical-map").status_code == 404
