"""API tests for M4.10 GET /api/viewer/{job_id}/diorama-splat & diorama-meta + bundle flags."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.collision.diorama_splat import DIORAMA_META_FILE, DIORAMA_SPLAT_FILE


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
def test_diorama_endpoints_and_bundle_flags(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    run_dir = cfg.runs_dir / "dio_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-dio",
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
        assert client.get("/api/viewer/run-dio/diorama-splat").status_code == 404
        assert client.get("/api/viewer/run-dio/diorama-meta").status_code == 404
        b0 = client.get("/api/viewer/run-dio/bundle").json()
        assert b0["has_diorama_splat"] is False
        assert b0["has_diorama_meta"] is False

        payload = b"\x00" * 64
        meta = {
            "version": 1,
            "source_file": "scene.splat",
            "is_indoor": False,
            "floor_z": 0.0,
            "ceiling_z": None,
            "default_cut_z": 5.0,
            "crop_bounds_enu": {"min": [-5.0, -5.0, -0.6], "max": [5.0, 5.0, 5.0]},
            "size_bytes": 64,
            "counts": {"raw": 10, "kept": 2},
            "params": {"min_opacity": 0.14},
        }
        (run_dir / DIORAMA_SPLAT_FILE).write_bytes(payload)
        (run_dir / DIORAMA_META_FILE).write_text(json.dumps(meta), encoding="utf-8")

        b1 = client.get("/api/viewer/run-dio/bundle").json()
        assert b1["has_diorama_splat"] is True
        assert b1["has_diorama_meta"] is True

        r_splat = client.get("/api/viewer/run-dio/diorama-splat")
        assert r_splat.status_code == 200
        assert r_splat.content == payload

        r_meta = client.get("/api/viewer/run-dio/diorama-meta")
        assert r_meta.status_code == 200
        assert r_meta.json()["counts"]["kept"] == 2
