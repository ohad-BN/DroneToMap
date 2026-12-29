"""CUDA-guarded tests for M7.P4 live foveated viewer REST, WebSocket & single-GPU mutex."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.foveated.camera import look_at_w2c

try:
    import torch

    _HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_CUDA = False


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


def _seed_synthetic_scene(run_dir: Path, seed: int = 0) -> None:
    from d2m.gs.export import export_ply
    from d2m.gs.init_points import GaussianModel, rgb_to_sh0

    run_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = 200
    means = torch.randn(n, 3, generator=gen) * 1.5 + torch.tensor([0.0, 6.0, 1.5])
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    scales_log = torch.full((n, 3), -1.6)
    opacities_logit = torch.full((n,), 2.0)
    rgb = torch.rand(n, 3, generator=gen)
    sh0 = rgb_to_sh0(rgb)
    shN = torch.zeros(n, 15, 3)

    model = GaussianModel(means, quats, scales_log, opacities_logit, sh0, shN, sh_degree=3)
    export_ply(model, run_dir / "splat.ply", min_opacity=0.01)

    path_payload = {
        "schema_version": "1.0",
        "enu_origin_m": [0.0, 0.0, 0.0],
        "frame_count": 10,
        "duration_s": 9.0,
        "total_length_m": 4.5,
        "frames": [
            {
                "frame_idx": i,
                "t_s": float(i),
                "pos": [0.0, float(i) * 0.5, 1.5],
                "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
            for i in range(10)
        ],
    }
    (run_dir / "path.json").write_text(json.dumps(path_payload, indent=2), encoding="utf-8")


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for foveated viewer tests")
def test_viewer_path_and_404(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_synthetic_scene(cfg.runs_dir / "scene_a", seed=1)

    app = create_app(cfg)
    with TestClient(app) as client:
        r_ok = client.get("/api/viewer/run-scene_a/path")
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["frame_count"] == 10
        assert len(body["frames"]) == 10

        assert client.get("/api/viewer/no-such-job/path").status_code == 404
        assert client.get("/api/viewer/bad..id/path").status_code == 400
        assert client.get("/api/viewer/..%2Fevil/path").status_code in {400, 404}


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for foveated viewer tests")
def test_viewer_post_render_jpeg_webp_and_free_viewmat(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_synthetic_scene(cfg.runs_dir / "scene_a", seed=2)

    app = create_app(cfg)
    with TestClient(app) as client:
        # JPEG FPV
        r_jpg = client.post(
            "/api/viewer/run-scene_a/render",
            json={
                "t_s": 2.5,
                "camera_mode": "fpv",
                "width": 320,
                "height": 180,
                "mode": "balanced",
                "fmt": "jpeg",
            },
        )
        assert r_jpg.status_code == 200
        assert r_jpg.headers["content-type"] == "image/jpeg"
        assert r_jpg.content[:3] == b"\xff\xd8\xff"
        for hdr in ("x-d2m-gpu-ms", "x-d2m-encode-ms", "x-d2m-vram-mb", "x-d2m-fps-gpu"):
            assert hdr in r_jpg.headers

        # WebP Chase & Overview
        r_webp = client.post(
            "/api/viewer/run-scene_a/render",
            json={
                "t_s": 4.0,
                "camera_mode": "chase",
                "width": 320,
                "height": 180,
                "mode": "aggressive",
                "fmt": "webp",
            },
        )
        assert r_webp.status_code == 200
        assert r_webp.headers["content-type"] == "image/webp"
        assert r_webp.content[:4] == b"RIFF" and r_webp.content[8:12] == b"WEBP"

        r_over = client.post(
            "/api/viewer/run-scene_a/render",
            json={"t_s": 1.0, "camera_mode": "overview", "width": 256, "height": 144, "mode": "off"},
        )
        assert r_over.status_code == 200
        assert r_over.content[:3] == b"\xff\xd8\xff"

        # Free viewmat
        vm = look_at_w2c((0.0, 0.0, 1.5), (0.0, 6.0, 1.5)).tolist()
        r_free = client.post(
            "/api/viewer/run-scene_a/render",
            json={"camera_mode": "free", "viewmat": vm, "width": 256, "height": 144, "mode": "balanced"},
        )
        assert r_free.status_code == 200
        assert r_free.content[:3] == b"\xff\xd8\xff"

        # camera_mode="free" without viewmat -> 400
        r_bad = client.post(
            "/api/viewer/run-scene_a/render",
            json={"camera_mode": "free", "width": 256, "height": 144},
        )
        assert r_bad.status_code == 400

        # Invalid viewmat shape -> 400
        r_shape = client.post(
            "/api/viewer/run-scene_a/render",
            json={"camera_mode": "free", "viewmat": [[1.0, 0.0]], "width": 256, "height": 144},
        )
        assert r_shape.status_code == 400


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for foveated viewer tests")
def test_viewer_ws_render_modes_gaze_swap_and_release(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_synthetic_scene(cfg.runs_dir / "scene_a", seed=3)
    _seed_synthetic_scene(cfg.runs_dir / "scene_b", seed=4)

    app = create_app(cfg)
    with TestClient(app) as client:
        with client.websocket_connect("/api/viewer/run-scene_a/render") as ws:
            reqs: list[dict[str, Any]] = [
                {"t_s": 0.5, "mode": "off", "width": 320, "height": 180},
                {
                    "t_s": 5.0,
                    "mode": "balanced",
                    "width": 320,
                    "height": 180,
                    "gaze_xy": [0.35, 0.65],
                    "debug_ring": True,
                },
                {"t_s": 2.0, "mode": "aggressive", "width": 320, "height": 180},
            ]
            for req in reqs:
                ws.send_json(req)
                meta = ws.receive_json()
                frame = ws.receive_bytes()
                assert meta["type"] == "frame"
                assert meta["mode"] == req["mode"]
                assert meta["width"] == 320 and meta["height"] == 180
                assert frame[:3] == b"\xff\xd8\xff"
                assert meta["bytes_len"] == len(frame)

        assert app.state.viewer_manager.active_job_id == "run-scene_a"
        assert app.state.active_gpu_owner == "viewer:run-scene_a"

        # Swap to scene_b -> single active session replaces scene_a
        r_swap = client.post(
            "/api/viewer/run-scene_b/render",
            json={"t_s": 1.0, "width": 256, "height": 144, "mode": "balanced"},
        )
        assert r_swap.status_code == 200
        assert app.state.viewer_manager.active_job_id == "run-scene_b"
        assert app.state.active_gpu_owner == "viewer:run-scene_b"

        rel = client.post("/api/viewer/run-scene_b/release")
        assert rel.status_code == 200
        rel_body = rel.json()
        assert rel_body["released"] is True
        assert rel_body["job_id"] == "run-scene_b"
        assert app.state.viewer_manager.active_job_id is None
        assert app.state.active_gpu_owner is None


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for foveated viewer tests")
def test_viewer_409_conflict_and_auto_yield_on_job_start(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_synthetic_scene(cfg.runs_dir / "scene_a", seed=5)

    app = create_app(cfg, mock_stage_delay_s=0.04)
    with TestClient(app) as client:
        # Load scene_a into viewer
        r_init = client.post(
            "/api/viewer/run-scene_a/render",
            json={"t_s": 0.0, "width": 256, "height": 144, "mode": "balanced"},
        )
        assert r_init.status_code == 200
        assert app.state.viewer_manager.active_job_id == "run-scene_a"

        # Enqueue a mock job -> before_gpu_acquire hook auto-yields viewer session!
        created = client.post(
            "/api/jobs",
            json={"dataset_name": "yield_test.OSV", "mock_mode": True},
        )
        assert created.status_code == 201
        job_id = created.json()["job_id"]

        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if (
                client.get(f"/api/jobs/{job_id}").json()["status"] == "completed"
                and app.state.active_gpu_owner is None
            ):
                break
            time.sleep(0.03)
        else:
            raise AssertionError("Mock job did not complete and release GPU lock")

        assert app.state.viewer_manager.active_job_id is None
        assert app.state.active_gpu_owner is None

        # Simulate active GPU job lock -> REST 409 & WS error code 409
        app.state.active_gpu_owner = "job:active-1"
        try:
            r_409 = client.post(
                "/api/viewer/run-scene_a/render",
                json={"t_s": 0.0, "width": 256, "height": 144},
            )
            assert r_409.status_code == 409

            with client.websocket_connect("/api/viewer/run-scene_a/render") as ws:
                ws.send_json({"t_s": 0.0, "width": 256, "height": 144})
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["code"] == 409
        finally:
            app.state.active_gpu_owner = None


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for foveated viewer tests")
def test_viewer_draws_the_reliability_map_only_when_the_run_has_one(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    run = cfg.runs_dir / "scene_a"
    _seed_synthetic_scene(run, seed=6)
    ask = {"t_s": 2.0, "width": 320, "height": 180, "mode": "off", "reliability": True}

    with TestClient(create_app(cfg)) as client:
        assert client.get("/api/viewer/run-scene_a/bundle").json()["has_reliability"] is False
        missing = client.post("/api/viewer/run-scene_a/render", json=ask)
        assert missing.status_code == 400 and "d2m-train reliability" in missing.json()["detail"]

        np.savez_compressed(run / "reliability.npz", error=np.zeros(200, np.uint8), views=np.full(200, 9, np.uint8))
        assert client.get("/api/viewer/run-scene_a/bundle").json()["has_reliability"] is True
        shown = client.post("/api/viewer/run-scene_a/render", json=ask)
        normal = client.post("/api/viewer/run-scene_a/render", json={**ask, "reliability": False})
        assert shown.status_code == normal.status_code == 200
        assert shown.content != normal.content


@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for foveated viewer tests")
def test_viewer_pick_answers_with_a_point_or_empty_space(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_synthetic_scene(cfg.runs_dir / "scene_a", seed=7)
    ahead = look_at_w2c(np.array([0.0, 0.0, 1.5]), np.array([0.0, 6.0, 1.5])).tolist()
    away = look_at_w2c(np.array([0.0, -5.0, 1.5]), np.array([0.0, -9.0, 1.5])).tolist()
    with TestClient(create_app(cfg)) as client:
        url = "/api/viewer/run-scene_a/pick"
        hit = client.post(url, json={"viewmat": ahead, "xy": [0.5, 0.5]}).json()
        assert 1.0 < hit["distance_m"] < 11.0 and len(hit["point"]) == 3
        assert client.post(url, json={"viewmat": away, "xy": [0.5, 0.5]}).json()["point"] is None
        assert client.post(url, json={"viewmat": ahead, "xy": [1.5, 0.5]}).status_code == 422
        assert client.post(url, json={"viewmat": [[1.0]], "xy": [0.5, 0.5]}).status_code == 400
        assert client.post("/api/viewer/none/pick", json={"viewmat": ahead, "xy": [0.5, 0.5]}).status_code == 404
