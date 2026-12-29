"""API tests for M3.3 collision/meta, collision/grid & hitboxes endpoints."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.collision.voxel_grid import decode_collision_grid, encode_collision_grid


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
def test_collision_and_hitboxes_endpoints(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    run_dir = cfg.runs_dir / "col_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    grid = np.zeros((4, 5, 3), dtype=bool)
    grid[1, 2, 1] = True
    compressed, meta = encode_collision_grid(grid, np.array([0.0, 0.0, 0.0]), 0.25, stats={"solid_voxels": 1})
    (run_dir / "collision_grid.bin").write_bytes(compressed)
    (run_dir / "collision_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-col",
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
        rm = client.get("/api/viewer/run-col/collision/meta")
        assert rm.status_code == 200
        assert rm.json()["dims"] == [4, 5, 3]

        rg = client.get("/api/viewer/run-col/collision/grid")
        assert rg.status_code == 200
        dec = decode_collision_grid(rg.content, rm.json())
        assert np.array_equal(dec, grid)

        rh0 = client.get("/api/viewer/run-col/hitboxes")
        assert rh0.status_code == 200
        assert rh0.json()["boxes"] == []

        put_res = client.put(
            "/api/viewer/run-col/hitboxes",
            json={
                "schema_version": "1.0",
                "coordinate_frame": "ENU_right_handed_meters",
                "boxes": [
                    {
                        "id": "bldg_1",
                        "label": "Main Building",
                        "type": "aabb",
                        "kind": "building",
                        "center": [5.0, 5.0, 2.0],
                        "size": [4.0, 4.0, 4.0],
                    }
                ],
            },
        )
        assert put_res.status_code == 200
        rh1 = client.get("/api/viewer/run-col/hitboxes")
        assert len(rh1.json()["boxes"]) == 1
        assert rh1.json()["boxes"][0]["id"] == "bldg_1"

        assert client.get("/api/viewer/..%2Fbad/collision/meta").status_code in (400, 404)
        assert client.get("/api/viewer/unknown/collision/meta").status_code == 404
