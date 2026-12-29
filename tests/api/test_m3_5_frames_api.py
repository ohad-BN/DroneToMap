"""API tests for M3.5 /frames, /frames/nearest & /frames/{id}/image."""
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


@pytest.mark.unit
def test_frames_lookup_nearest_and_image_serving(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    ext_dir = tmp_path / "extracted"
    (ext_dir / "front").mkdir(parents=True)
    (ext_dir / "rear").mkdir(parents=True)
    (ext_dir / "front" / "f01.jpg").write_bytes(b"\xff\xd8\xffFRONT1")
    (ext_dir / "rear" / "r01.jpg").write_bytes(b"\xff\xd8\xffREAR1")
    (ext_dir / "front" / "f02.jpg").write_bytes(b"\xff\xd8\xffFRONT2")
    (ext_dir / "rear" / "r02.jpg").write_bytes(b"\xff\xd8\xffREAR2")

    manifest_path = ext_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "keyframes": [
                    {"frame_idx": 1, "front_path": "front/f01.jpg", "rear_path": "rear/r01.jpg"},
                    {"frame_idx": 2, "front_path": "front/f02.jpg", "rear_path": "rear/r02.jpg"},
                ]
            }
        ),
        encoding="utf-8",
    )
    poses = {
        "enu_origin_m": [0, 0, 0],
        "source_manifest": str(manifest_path),
        "top_lens": {"f": 278.0, "cx": 512.0, "cy": 512.0, "width": 1024, "height": 1024},
        "poses": [
            {"frame_idx": 1, "t_s": 0.0, "local_pos_m": [0.0, 0.0, 2.0], "att_wxyz": [1, 0, 0, 0]},
            {"frame_idx": 2, "t_s": 1.0, "local_pos_m": [0.0, 10.0, 2.0], "att_wxyz": [1, 0, 0, 0]},
        ],
    }

    run_dir = cfg.runs_dir / "frames_run"
    run_dir.mkdir(parents=True)
    (run_dir / "splat.ply").write_bytes(b"ply\nend_header\n")
    (run_dir / "path.json").write_text(json.dumps({"frames": []}), encoding="utf-8")
    build_and_write_bundle(run_dir, engine="d2m_v2", pose_manifest=poses, manifest_path=manifest_path)

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-frames",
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
        rf = client.get("/api/viewer/run-frames/frames")
        assert rf.status_code == 200
        assert rf.json()["frame_count"] == 2
        assert rf.json()["rig_extrinsics"]["top_lens"]["f"] == 278.0

        rn = client.get("/api/viewer/run-frames/frames/nearest?x=0&y=8.5&z=2")
        assert rn.status_code == 200
        assert rn.json()["frame"]["frame_id"] == "000002"
        assert rn.json()["prev_frame_id"] == "000001"
        assert rn.json()["next_frame_id"] is None

        ri_f = client.get("/api/viewer/run-frames/frames/000002/image?lens=front")
        assert ri_f.status_code == 200
        assert ri_f.content == b"\xff\xd8\xffFRONT2"

        ri_r = client.get("/api/viewer/run-frames/frames/000002/image?lens=rear")
        assert ri_r.status_code == 200
        assert ri_r.content == b"\xff\xd8\xffREAR2"

        assert client.get("/api/viewer/run-frames/frames/000002/image?lens=equirect").status_code == 404
        assert client.get("/api/viewer/run-frames/frames/..%2Fbad/image?lens=front").status_code in (400, 404)
        assert client.get("/api/viewer/run-frames/frames/999999/image?lens=front").status_code == 404
