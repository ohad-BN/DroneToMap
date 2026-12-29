"""API tests for M3.1 GET /api/viewer/{job_id}/bundle endpoint."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.bundle import build_and_write_bundle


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


def _register_run_job(app, job_id: str, run_dir: Path) -> None:
    now = time.time()
    rec = JobRecord(
        job_id=job_id,
        dataset_name="DJI_test.OSV",
        status="completed",
        progress_pct=100.0,
        created_ts=now,
        updated_ts=now,
        read_only=True,
        source_run_dir=str(run_dir),
        metrics={
            "scene_path": str(run_dir / "splat.ply"),
            "path_json": str(run_dir / "path.json"),
        },
    )
    app.state.store.save(rec)


@pytest.mark.unit
def test_viewer_bundle_endpoint_explicit_and_fallback_and_security(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    # 1. Legacy run without scene_bundle.json -> synthesized_fallback=True
    legacy_dir = cfg.runs_dir / "legacy_run"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (legacy_dir / "path.json").write_text(
        json.dumps({"frames": [{"frame_idx": 1, "t_s": 0.0, "pos": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0]}]}),
        encoding="utf-8",
    )
    _register_run_job(app, "run-legacy", legacy_dir)

    # 2. Modern bundle with engine="devenav" and private extracted_dir (must NOT leak!)
    dev_dir = cfg.runs_dir / "devenav_run"
    dev_dir.mkdir(parents=True)
    (dev_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (dev_dir / "skybox.npz").write_bytes(b"npz")
    (dev_dir / "path.json").write_text(
        json.dumps({"frames": [{"frame_idx": 5, "t_s": 0.0, "pos": [1, 2, 3], "quat_wxyz": [1, 0, 0, 0]}]}),
        encoding="utf-8",
    )
    ext_dir = tmp_path / "secret_host_extracted"
    ext_dir.mkdir(parents=True)
    mf = ext_dir / "manifest.json"
    mf.write_text(json.dumps({"keyframes": [{"frame_idx": 5, "front_path": "front/f5.jpg"}]}), encoding="utf-8")
    poses = {
        "enu_origin_m": [0.0, 0.0, 0.0],
        "source_manifest": str(mf),
        "top_lens": {"f": 280.0},
        "poses": [{"frame_idx": 5, "t_s": 0.0, "local_pos_m": [1, 2, 3], "att_wxyz": [1, 0, 0, 0]}],
    }
    build_and_write_bundle(dev_dir, engine="devenav", pose_manifest=poses, manifest_path=mf)
    _register_run_job(app, "run-devenav", dev_dir)

    with TestClient(app) as client:
        r1 = client.get("/api/viewer/run-legacy/bundle")
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["synthesized_fallback"] is True
        assert d1["has_splat"] is True
        assert d1["has_path"] is True
        assert d1["has_frames"] is False

        r2 = client.get("/api/viewer/run-devenav/bundle")
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["synthesized_fallback"] is False
        assert d2["engine"] == "devenav"
        assert d2["has_skybox"] is True
        assert d2["has_frames"] is True
        assert d2["frame_count"] == 1
        assert d2["frame_format"] == "dual_fisheye"
        assert d2["has_rig_extrinsics"] is True
        assert "extracted_dir" not in d2
        assert "source_manifest" not in d2

        r_bad = client.get("/api/viewer/..%2Fetc/bundle")
        assert r_bad.status_code in (400, 404)
        r_missing = client.get("/api/viewer/does_not_exist/bundle")
        assert r_missing.status_code == 404
