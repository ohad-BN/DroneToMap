"""API tests for M4.7 ESDF and TSDF Surface Nets proxy mesh endpoints."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.collision.tsdf_esdf import (
    ESDF_GRID_FILE,
    ESDF_META_FILE,
    TSDF_MESH_FILE,
    decode_esdf_grid,
    decode_tsdf_mesh,
    encode_esdf_grid,
    encode_tsdf_mesh,
)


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
def test_esdf_and_tsdf_mesh_endpoints(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    run_dir = cfg.runs_dir / "tsdf_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-tsdf",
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
        # Clean 404 when absent (legacy runs)
        assert client.get("/api/viewer/run-tsdf/esdf/meta").status_code == 404
        assert client.get("/api/viewer/run-tsdf/esdf").status_code == 404
        assert client.get("/api/viewer/run-tsdf/tsdf-mesh").status_code == 404

        esdf = np.linspace(-0.5, 1.5, 8 * 8 * 4, dtype=np.float32).reshape(8, 8, 4)
        esdf_bytes, esdf_meta = encode_esdf_grid(
            esdf, np.array([0.0, 0.0, 0.0]), 0.25, esdf_min_m=-0.8, esdf_max_m=2.4
        )
        (run_dir / ESDF_GRID_FILE).write_bytes(esdf_bytes)
        (run_dir / ESDF_META_FILE).write_text(json.dumps(esdf_meta), encoding="utf-8")

        pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        idx = np.array([[0, 1, 2]], dtype=np.uint32)
        (run_dir / TSDF_MESH_FILE).write_bytes(encode_tsdf_mesh(pos, nrm, idx))

        r_meta = client.get("/api/viewer/run-tsdf/esdf/meta")
        assert r_meta.status_code == 200
        meta_json = r_meta.json()
        assert meta_json["encoding"] == "zlib_int8_xmajor"
        assert meta_json["dims"] == [8, 8, 4]

        r_esdf = client.get("/api/viewer/run-tsdf/esdf")
        assert r_esdf.status_code == 200
        decoded = decode_esdf_grid(r_esdf.content, meta_json)
        assert decoded.shape == (8, 8, 4)
        assert np.max(np.abs(decoded - esdf)) < 0.02

        r_mesh = client.get("/api/viewer/run-tsdf/tsdf-mesh")
        assert r_mesh.status_code == 200
        p2, n2, i2 = decode_tsdf_mesh(r_mesh.content)
        assert np.array_equal(p2, pos)
        assert np.array_equal(n2, nrm)
        assert np.array_equal(i2, idx)

        r_bundle = client.get("/api/viewer/run-tsdf/bundle")
        assert r_bundle.status_code == 200
        b = r_bundle.json()
        assert b["has_esdf"] is True
        assert b["has_tsdf_mesh"] is True
        assert b["has_hologram_points"] is False

        assert client.get("/api/viewer/..%2Fbad/esdf").status_code in (400, 404)
        assert client.get("/api/viewer/unknown/tsdf-mesh").status_code == 404
