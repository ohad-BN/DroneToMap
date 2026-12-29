"""M3.6.P2 Contract portability self-test (verifies engine-agnostic bundle layer)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobRecord
from d2m.bundle import build_and_write_bundle
from d2m.collision.cli import main as collision_cli_main
from d2m.gs.export import export_ply
from d2m.gs.init_points import GaussianModel, rgb_to_sh0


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
def test_bundle_portability_full_v3_pipeline(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg)

    ext_dir = tmp_path / "ext"
    (ext_dir / "front").mkdir(parents=True)
    (ext_dir / "rear").mkdir(parents=True)
    (ext_dir / "front" / "f1.jpg").write_bytes(b"\xff\xd8\xffFRONT")
    (ext_dir / "rear" / "r1.jpg").write_bytes(b"\xff\xd8\xffREAR")
    mf = ext_dir / "manifest.json"
    mf.write_text(
        json.dumps({"keyframes": [{"frame_idx": 1, "front_path": "front/f1.jpg", "rear_path": "rear/r1.jpg"}]}),
        encoding="utf-8",
    )

    run_dir = cfg.runs_dir / "alt_bundle_run"
    run_dir.mkdir(parents=True)
    n = 150
    means = torch.randn(n, 3) * 0.4 + torch.tensor([0.0, 5.0, 1.5])
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    export_ply(
        GaussianModel(
            means,
            quats,
            torch.full((n, 3), -2.2),
            torch.full((n,), 2.5),
            rgb_to_sh0(torch.rand(n, 3)),
            torch.zeros(n, 15, 3),
            sh_degree=3,
        ),
        run_dir / "splat.ply",
    )
    (run_dir / "path.json").write_text(
        json.dumps(
            {
                "frames": [
                    {"frame_idx": 1, "t_s": 0.0, "pos": [0.0, 0.0, 1.5], "quat_wxyz": [1, 0, 0, 0]},
                    {"frame_idx": 2, "t_s": 1.0, "pos": [0.0, 2.5, 1.5], "quat_wxyz": [1, 0, 0, 0]},
                ]
            }
        ),
        encoding="utf-8",
    )
    poses = {
        "enu_origin_m": [0, 0, 0],
        "source_manifest": str(mf),
        "poses": [{"frame_idx": 1, "t_s": 0.0, "local_pos_m": [0.0, 0.0, 1.5], "att_wxyz": [1, 0, 0, 0]}],
    }

    build_and_write_bundle(run_dir, engine="d2m_v1", pose_manifest=poses, manifest_path=mf)
    assert collision_cli_main(["build", str(run_dir), "--min-group", "5"]) == 0

    now = time.time()
    app.state.store.save(
        JobRecord(
            job_id="run-alt",
            dataset_name="DJI_alt.OSV",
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
        rb = client.get("/api/viewer/run-alt/bundle").json()
        assert rb["has_collision"] is True
        assert rb["has_frames"] is True
        assert client.get("/api/viewer/run-alt/collision/meta").status_code == 200
        assert client.get("/api/viewer/run-alt/course?preset=path_gates").status_code == 200
        assert client.get("/api/viewer/run-alt/frames/nearest?x=0&y=0&z=1.5").status_code == 200
        assert client.get("/api/viewer/run-alt/frames/000001/image?lens=front").status_code == 200
