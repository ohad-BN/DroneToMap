"""Real-data E2E integration tests for M7 FastAPI service (M7.P5.2)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.bench.compare import E6_FIXTURE, compare_records
from d2m.bench.schema import load_benchmark

try:
    import torch

    _HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_DATA_DIR = REPO_ROOT.parent / "data"
REAL_RUNS_DIR = Path(r"C:\d2m_cache\runs")
EXPECTED_CLIPS = {
    "DJI_20261125163318_0005_D.OSV",
    "DJI_20261125163926_0006_D.OSV",
    "DJI_20261207143158_0008_D.OSV",
}


def _real_settings(tmp_path: Path) -> APISettings:
    cfg = APISettings(
        repo_root=REPO_ROOT,
        cache_dir=Path(r"C:\d2m_cache"),
        data_dir=REAL_DATA_DIR,
        uploads_dir=tmp_path / "uploads",
        jobs_dir=tmp_path / "jobs",
        runs_dir=REAL_RUNS_DIR,
    )
    cfg.ensure_dirs()
    return cfg


@pytest.mark.integration
def test_real_health_datasets_and_osv_inspect(tmp_path: Path) -> None:
    if not REAL_DATA_DIR.is_dir():
        pytest.skip(f"Real data dir not found: {REAL_DATA_DIR}")
    if not (REAL_DATA_DIR / "DJI_20261125163318_0005_D.OSV").is_file():
        pytest.skip("Real 0005_D.OSV clip not available.")

    app = create_app(_real_settings(tmp_path))
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        health = h.json()
        assert health["status"] == "ok"
        assert health["cuda_available"] is True
        assert health["gpu_name"] and "RTX" in health["gpu_name"]
        assert health["cache_ascii_clean"] is True
        assert health["gsplat_opacity_reset_status"] in {"patched", "ok"}
        assert health["vram_hard_limit_mb"] == 7200.0

        ds = client.get("/api/datasets")
        assert ds.status_code == 200
        items = ds.json()
        names = {item["name"] for item in items}
        assert not any(n.startswith("._") for n in names)
        assert EXPECTED_CLIPS <= names

        insp = client.post(
            "/api/osv/inspect",
            json={"dataset_name": "DJI_20261125163318_0005_D.OSV"},
        )
        assert insp.status_code == 200
        info = insp.json()
        assert len(info["video_fisheye_indices"]) == 2
        assert len(info["cam_meta_indices"]) >= 1
        assert info["has_gps_or_meta"] is True
        assert info["duration_s"] is not None and info["duration_s"] > 0
        assert info["anomalies"] == []


@pytest.mark.integration
@pytest.mark.cuda
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA GPU required for real foveated WS E2E test")
def test_real_m6_slice_range_compare_and_ws_foveated_stream(tmp_path: Path) -> None:
    m6_dir = REAL_RUNS_DIR / "m6_slice_30s"
    if not m6_dir.is_dir():
        pytest.skip(f"Pre-built real run not found: {m6_dir}")

    app = create_app(_real_settings(tmp_path))
    with TestClient(app) as client:
        jobs = client.get("/api/jobs")
        assert jobs.status_code == 200
        job_ids = {j["job_id"] for j in jobs.json()}
        assert "run-m6_slice_30s" in job_ids
        assert "run-m5_slice_30s" in job_ids

        arts = client.get("/api/jobs/run-m6_slice_30s/artifacts")
        assert arts.status_code == 200
        art_names = {a["name"] for a in arts.json()}
        assert {
            "splat.ply",
            "scene.splat",
            "path.json",
            "m6_benchmark.json",
            "foveated_ab_comparison.jpg",
        } <= art_names

        # HTTP 206 byte-range check on real scene.splat
        r_range = client.get(
            "/api/jobs/run-m6_slice_30s/artifacts/scene.splat",
            headers={"Range": "bytes=0-4095"},
        )
        assert r_range.status_code == 206
        assert len(r_range.content) == 4096
        assert r_range.headers["content-range"].startswith("bytes 0-4095/")
        assert r_range.headers["accept-ranges"] == "bytes"

        # Exact compare/e6 parity & strict RFC 8259 JSON
        cmp_resp = client.get("/api/jobs/run-m6_slice_30s/compare/e6")
        assert cmp_resp.status_code == 200
        json.loads(cmp_resp.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        expected = compare_records(
            load_benchmark(m6_dir / "m6_benchmark.json"),
            load_benchmark(E6_FIXTURE),
        )
        assert cmp_resp.json() == expected
        assert cmp_resp.json()["vram"]["pass"] is True

        # Trajectory path check
        path_resp = client.get("/api/viewer/run-m6_slice_30s/path")
        assert path_resp.status_code == 200
        path_body = path_resp.json()
        assert path_body["frame_count"] == 104
        assert len(path_body["frames"]) == 104

        # Live CUDA foveated 720p WebSocket stream on real m6_slice_30s
        requests: list[dict[str, Any]] = [
            {"t_s": 12.0, "mode": "off", "width": 1280, "height": 720, "fmt": "jpeg"},
            {
                "t_s": 18.0,
                "mode": "balanced",
                "width": 1280,
                "height": 720,
                "debug_ring": True,
                "fmt": "jpeg",
            },
            {"t_s": 24.0, "mode": "aggressive", "width": 1280, "height": 720, "fmt": "jpeg"},
        ]
        with client.websocket_connect("/api/viewer/run-m6_slice_30s/render") as ws:
            for req in requests:
                ws.send_json(req)
                meta = ws.receive_json()
                img = ws.receive_bytes()
                assert meta["type"] == "frame"
                assert meta["mode"] == req["mode"]
                assert meta["width"] == 1280 and meta["height"] == 720
                assert img[:3] == b"\xff\xd8\xff"
                assert meta["gpu_ms"] > 0.0
                assert meta["fps_gpu_est"] > 0.0
                assert meta["vram_mb"] < 3500.0

        # Explicit VRAM release
        rel = client.post("/api/viewer/run-m6_slice_30s/release")
        assert rel.status_code == 200
        rel_body = rel.json()
        assert rel_body["released"] is True
        assert rel_body["vram_allocated_mb"] < 100.0
        assert app.state.active_gpu_owner is None
