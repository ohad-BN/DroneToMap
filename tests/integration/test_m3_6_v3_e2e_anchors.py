"""M3.6.P1 E2E verification against real already-trained outdoor & indoor anchors (zero re-train)."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.collision.voxel_grid import decode_collision_grid

_CACHE_ROOT = Path(os.environ.get("D2M_CACHE_DIR", r"C:\d2m_cache"))
_OUTDOOR_DIR = _CACHE_ROOT / "runs" / "m2_5_0006_120s"
_INDOOR_DIR = _CACHE_ROOT / "runs" / "v2_indoor_0006_150_210"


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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("job_id", "run_dir", "expected_frames"),
    [
        ("run-m2_5_0006_120s", _OUTDOOR_DIR, 376),
        ("run-v2_indoor_0006_150_210", _INDOOR_DIR, 103),
    ],
)
def test_v3_e2e_real_anchor_endpoints(
    tmp_path: Path, job_id: str, run_dir: Path, expected_frames: int
) -> None:
    if not (run_dir / "scene_bundle.json").is_file():
        pytest.skip(f"Real anchor run not present on disk: {run_dir}")

    cfg = _make_settings(tmp_path)
    app = create_app(cfg)
    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id=job_id,
            dataset_name="DJI_20261125163926_0006_D.OSV",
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
    )

    with TestClient(app) as client:
        rb = client.get(f"/api/viewer/{job_id}/bundle")
        assert rb.status_code == 200
        b = rb.json()
        assert b["engine"] == "d2m_v2"
        assert b["has_splat"] is True
        assert b["has_path"] is True
        assert b["has_frames"] is True
        assert b["frame_count"] == expected_frames
        assert b["has_collision"] is True
        assert b["has_rig_extrinsics"] is True

        rm = client.get(f"/api/viewer/{job_id}/collision/meta")
        assert rm.status_code == 200
        rg = client.get(f"/api/viewer/{job_id}/collision/grid")
        assert rg.status_code == 200
        grid = decode_collision_grid(rg.content, rm.json())
        assert grid.sum() > 0

        for preset in ("path_gates", "hover_box", "slalom"):
            rc = client.get(f"/api/viewer/{job_id}/course?preset={preset}")
            assert rc.status_code == 200
            assert len(rc.json()["gates"]) >= 1

        rn = client.get(f"/api/viewer/{job_id}/frames/nearest?x=0&y=0&z=1.5")
        assert rn.status_code == 200
        fid = rn.json()["frame"]["frame_id"]

        ri_f = client.get(f"/api/viewer/{job_id}/frames/{fid}/image?lens=front")
        assert ri_f.status_code == 200
        assert ri_f.content[:2] == b"\xff\xd8"  # valid JPEG SOI
