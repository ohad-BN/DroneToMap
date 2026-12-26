"""Tests for M7.P3 jobs routes, HTTP 206 byte-range artifacts, compare/e6 & WS telemetry."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.bench.compare import E6_FIXTURE, compare_records
from d2m.bench.schema import load_benchmark


def _make_settings(tmp_path: Path, **overrides: Any) -> APISettings:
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
        ws_poll_interval_s=0.05,
        **overrides,
    )
    cfg.ensure_dirs()
    return cfg


def _wait_for_status(
    client: TestClient,
    job_id: str,
    target_statuses: set[str],
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in target_statuses:
            return data
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not reach {target_statuses} within {timeout_s}s")


def _seed_imported_m5_m6(runs_dir: Path) -> None:
    m5_dir = runs_dir / "m5_slice"
    m6_dir = runs_dir / "m6_slice"
    m5_dir.mkdir(parents=True, exist_ok=True)
    m6_dir.mkdir(parents=True, exist_ok=True)

    (m5_dir / "splat.ply").write_text("ply\nformat ascii 1.0\nend_header\n", encoding="utf-8")
    (m5_dir / "scene.splat").write_bytes(b"0123456789ABCDEF" * 32)
    (m5_dir / "path.json").write_text(json.dumps({"frames": [{"t_s": 0.0}]}), encoding="utf-8")

    m6_bench = {
        "schema_version": "1.0",
        "run_id": "m6_slice",
        "dataset": "DJI_20261125_0005_D.OSV",
        "frame_count": 104,
        "slice_start_s": 10.0,
        "slice_end_s": 40.0,
        "stage_times": {
            "demux_s": 0.0,
            "depth_s": 102.193,
            "pose_s": 72.546,
            "opt_s": 310.254,
            "blindspots_s": 14.439,
            "export_s": 0.482,
            "total_s": 499.914,
        },
        "quality": {
            "psnr_onpath_db": 22.468,
            "ssim_onpath": 0.68952,
            "lpips_onpath": None,
            "psnr_offpath_1_4m_db": 13.2995,
        },
        "trajectory": {
            "path_closure_horiz_m": 46.26,
            "path_closure_vert_m": 5.44,
            "rot_consistency_deg": 0.361,
            "reproj_error_px": 0.6589,
        },
        "render": {
            "fps_median": 278.22,
            "fps_p1": 220.99,
            "frame_time_ms_median": 3.594,
            "foveated_enabled": True,
            "foveal_psnr_db": 38.786,
        },
        "gaussian_count": 425510,
        "export_size_mb": 113.625,
        "peak_vram_mb": 893.85,
        "notes": "seeded m6 run",
    }
    (m6_dir / "m6_benchmark.json").write_text(json.dumps(m6_bench, indent=2), encoding="utf-8")
    (m6_dir / "m6_render_report.json").write_text(
        json.dumps(
            {
                "scene_path": str((m5_dir / "splat.ply").resolve()),
                "path_json": str((m5_dir / "path.json").resolve()),
                "gaussian_count": 425510,
                "peak_vram_mb": 323.29,
                "resolutions": {"1920x1080": {"balanced": {"fps_median": 278.22}}},
            }
        ),
        encoding="utf-8",
    )


def test_mock_job_crud_and_ws_stream(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, mock_stage_delay_s=0.05)

    with TestClient(app) as client:
        # Missing real dataset -> 404, traversal dataset name -> 400
        assert client.post("/api/jobs", json={"dataset_name": "missing.OSV", "mock_mode": False}).status_code == 404
        assert client.post("/api/jobs", json={"dataset_name": "../bad.OSV", "mock_mode": False}).status_code == 400
        assert client.post("/api/jobs", json={"dataset_name": "../bad.OSV", "mock_mode": True}).status_code == 400

        created = client.post(
            "/api/jobs",
            json={"dataset_name": "demo_flight.OSV", "mock_mode": True},
        )
        assert created.status_code == 201
        job_id = created.json()["job_id"]

        frames: list[dict[str, Any]] = []
        with client.websocket_connect(f"/api/jobs/{job_id}/stream") as ws:
            while True:
                msg = ws.receive_json()
                frames.append(msg)
                assert math.isfinite(msg["vram_mb"])
                if msg["type"] in {"terminal", "error"} or (
                    msg["type"] == "snapshot" and msg["status"] in {"completed", "failed", "cancelled"}
                ):
                    break

        assert frames[0]["type"] == "snapshot"
        final_frame = frames[-1]
        assert final_frame["status"] == "completed"
        assert final_frame["progress_pct"] == 100.0
        collected_logs = [ln for f in frames for ln in f["log_lines"]]
        assert len(collected_logs) > 0

        listed = client.get("/api/jobs").json()
        assert any(j["job_id"] == job_id for j in listed)

        detail = client.get(f"/api/jobs/{job_id}").json()
        assert detail["status"] == "completed"

        logs_resp = client.get(f"/api/jobs/{job_id}/logs?lines=50")
        assert logs_resp.status_code == 200
        assert len(logs_resp.json()["lines"]) > 0

        # Missing job WS -> error frame
        with client.websocket_connect("/api/jobs/no-such-job/stream") as ws_err:
            err_msg = ws_err.receive_json()
            assert err_msg["type"] == "error"


def test_cancel_resume_and_readonly_conflict(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_imported_m5_m6(cfg.runs_dir)
    app = create_app(cfg, mock_stage_delay_s=0.30)

    with TestClient(app) as client:
        # Imported read-only runs cannot be cancelled or resumed -> 409
        assert client.post("/api/jobs/run-m6_slice/cancel").status_code == 409
        assert client.post("/api/jobs/run-m6_slice/resume").status_code == 409

        r = client.post("/api/jobs", json={"dataset_name": "cancel_api.OSV", "mock_mode": True})
        assert r.status_code == 201
        job_id = r.json()["job_id"]

        # Wait until extract completes and job is still running
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            snap = client.get(f"/api/jobs/{job_id}").json()
            ext = next(s for s in snap["stages"] if s["name"] == "extract")
            if ext["status"] == "completed" and snap["status"] == "running":
                break
            time.sleep(0.02)
        else:
            raise AssertionError("extract did not finish before cancel deadline")

        assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 200
        cancelled = _wait_for_status(client, job_id, {"cancelled"}, timeout_s=15.0)
        assert cancelled["status"] == "cancelled"

        app.state.orchestrator.mock_stage_delay_s = 0.04
        assert client.post(f"/api/jobs/{job_id}/resume").status_code == 200
        resumed = _wait_for_status(client, job_id, {"completed"}, timeout_s=20.0)
        assert resumed["status"] == "completed"

        logs = "\n".join(client.get(f"/api/jobs/{job_id}/logs?lines=500").json()["lines"])
        assert "[resume] Skipping completed stage 'extract'" in logs


def test_artifacts_range_206_416_traversal_and_compare_e6(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    assert cfg.runs_dir is not None
    _seed_imported_m5_m6(cfg.runs_dir)
    app = create_app(cfg, mock_stage_delay_s=0.04)

    with TestClient(app) as client:
        # 1. Mock job artifacts, Range 206, 416, traversal, compare/e6
        created = client.post("/api/jobs", json={"dataset_name": "art_test.OSV", "mock_mode": True})
        assert created.status_code == 201
        job_id = created.json()["job_id"]
        _wait_for_status(client, job_id, {"completed"}, timeout_s=20.0)

        art_list = client.get(f"/api/jobs/{job_id}/artifacts")
        assert art_list.status_code == 200
        names = {a["name"] for a in art_list.json()}
        assert {"splat.ply", "scene.splat", "path.json", "m6_benchmark.json", "worker.log"} <= names

        full_resp = client.get(f"/api/jobs/{job_id}/artifacts/scene.splat")
        assert full_resp.status_code == 200
        assert full_resp.headers.get("accept-ranges") == "bytes"
        full_bytes = full_resp.content
        assert len(full_bytes) == 512

        part_resp = client.get(
            f"/api/jobs/{job_id}/artifacts/scene.splat",
            headers={"Range": "bytes=0-31"},
        )
        assert part_resp.status_code == 206
        assert part_resp.headers.get("content-range") == f"bytes 0-31/{len(full_bytes)}"
        assert part_resp.headers.get("content-length") == "32"
        assert part_resp.content == full_bytes[:32]

        suffix_resp = client.get(
            f"/api/jobs/{job_id}/artifacts/scene.splat",
            headers={"Range": "bytes=-16"},
        )
        assert suffix_resp.status_code == 206
        assert suffix_resp.content == full_bytes[-16:]

        oob_resp = client.get(
            f"/api/jobs/{job_id}/artifacts/scene.splat",
            headers={"Range": "bytes=999999-1000000"},
        )
        assert oob_resp.status_code == 416

        # Path traversal security checks
        assert client.get(f"/api/jobs/{job_id}/artifacts/..%2Fjob.json").status_code == 400
        assert client.get(f"/api/jobs/{job_id}/artifacts/sub/file.json").status_code == 400
        assert client.get(f"/api/jobs/{job_id}/artifacts/../../etc/passwd").status_code in {400, 404}

        # Exact compare/e6 parity for mock job
        mock_bench_path = (
            cfg.jobs_dir / job_id / "stages" / "render_bench" / "m6_benchmark.json"  # type: ignore[operator]
        )
        expected_mock = compare_records(load_benchmark(mock_bench_path), load_benchmark(E6_FIXTURE))
        cmp_mock = client.get(f"/api/jobs/{job_id}/compare/e6")
        assert cmp_mock.status_code == 200
        json.loads(cmp_mock.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert cmp_mock.json() == expected_mock

        # 2. Imported m6 run aliases (splat.ply/scene.splat/path.json from m5_slice) + compare/e6 parity
        m6_arts = {a["name"] for a in client.get("/api/jobs/run-m6_slice/artifacts").json()}
        assert {"splat.ply", "scene.splat", "path.json", "m6_benchmark.json"} <= m6_arts

        m6_range = client.get(
            "/api/jobs/run-m6_slice/artifacts/scene.splat",
            headers={"Range": "bytes=0-15"},
        )
        assert m6_range.status_code == 206
        assert m6_range.content == b"0123456789ABCDEF"

        m6_bench_path = cfg.runs_dir / "m6_slice" / "m6_benchmark.json"
        expected_m6 = compare_records(load_benchmark(m6_bench_path), load_benchmark(E6_FIXTURE))
        cmp_m6 = client.get("/api/jobs/run-m6_slice/compare/e6")
        assert cmp_m6.status_code == 200
        json.loads(cmp_m6.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert cmp_m6.json() == expected_m6
