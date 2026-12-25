"""Unit and security tests for M7.P1 FastAPI core endpoints (health, datasets, upload, inspect)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from d2m.api import APISettings, create_app
from d2m.api.schemas import JobCreateRequest, ViewerRenderRequest
from d2m.api.security import (
    PathSecurityError,
    StrictJSONResponse,
    reject_nan_json,
    resolve_safe_child,
    sanitize_filename,
    validate_osv_extension,
)


def _make_settings(tmp_path: Path, **overrides: Any) -> APISettings:
    cache_dir = tmp_path / "cache"
    data_dir = tmp_path / "data"
    uploads_dir = cache_dir / "uploads"
    jobs_dir = cache_dir / "jobs"
    runs_dir = cache_dir / "runs"
    data_dir.mkdir(parents=True, exist_ok=True)
    return APISettings(
        repo_root=tmp_path,
        cache_dir=cache_dir,
        data_dir=data_dir,
        uploads_dir=uploads_dir,
        jobs_dir=jobs_dir,
        runs_dir=runs_dir,
        **overrides,
    )


def test_health_endpoint_schema_and_strict_json(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["cuda_available"], bool)
    assert body["vram_hard_limit_mb"] == 7200.0
    assert isinstance(body["cache_ascii_clean"], bool)
    assert "gsplat_opacity_reset_status" in body
    assert body["active_gpu_owner"] is None
    # Verify strict RFC 8259 JSON (no NaN/Infinity tokens)
    json.loads(resp.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_datasets_lists_osv_and_filters_sidecars_and_parts(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    assert settings.data_dir is not None and settings.uploads_dir is not None
    settings.ensure_dirs()

    (settings.data_dir / "DJI_0005_D.OSV").write_bytes(b"real-data-5")
    (settings.data_dir / "clip_lower.osv").write_bytes(b"lower-osv")
    (settings.data_dir / "._DJI_0005_D.OSV").write_bytes(b"appledouble")
    (settings.data_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    (settings.data_dir / "video.mp4").write_bytes(b"ignore mp4")
    (settings.uploads_dir / "uploaded_01.OSV").write_bytes(b"uploaded-bytes")
    (settings.uploads_dir / ".partial.OSV.abc.part").write_bytes(b"incomplete")
    # Case-insensitive collision: uploads should take precedence over data_dir
    (settings.uploads_dir / "dji_0005_d.osv").write_bytes(b"override-5-bytes!")

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.get("/api/datasets")

    assert resp.status_code == 200
    items = resp.json()
    by_lower = {item["name"].lower(): item for item in items}
    assert set(by_lower.keys()) == {"dji_0005_d.osv", "clip_lower.osv", "uploaded_01.osv"}
    assert by_lower["dji_0005_d.osv"]["source"] == "uploads"
    assert by_lower["dji_0005_d.osv"]["size_bytes"] == len(b"override-5-bytes!")
    assert by_lower["clip_lower.osv"]["source"] == "data_dir"
    assert by_lower["uploaded_01.osv"]["source"] == "uploads"


def test_streamed_osv_upload_roundtrip_multi_chunk(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, upload_chunk_bytes=1024 * 1024)
    app = create_app(settings)
    assert settings.uploads_dir is not None

    # >2.5 MiB payload ensures multiple 1 MiB stream reads
    payload = (b"D2M_OSV_CHUNK_" * 200_000)[: int(2.6 * 1024 * 1024)]
    with TestClient(app) as client:
        resp = client.post(
            "/api/datasets/upload",
            files={"file": ("Flight_Test_01.OSV", payload, "application/octet-stream")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "Flight_Test_01.OSV"
        assert data["source"] == "uploads"
        assert data["size_bytes"] == len(payload)

        saved = settings.uploads_dir / "Flight_Test_01.OSV"
        assert saved.is_file()
        assert saved.read_bytes() == payload
        assert list(settings.uploads_dir.glob("*.part")) == []

        listing = client.get("/api/datasets").json()
        assert any(item["name"] == "Flight_Test_01.OSV" for item in listing)


@pytest.mark.parametrize(
    "bad_name",
    [
        "clip.mp4",
        "notes.txt",
        ".osv",
        "._DJI_0005_D.OSV",
        "../evil.osv",
        "..\\evil.osv",
        "/etc/evil.osv",
        "C:evil.osv",
        "sub/evil.osv",
        "weird..name.osv",
    ],
)
def test_upload_rejects_bad_extension_and_traversal(tmp_path: Path, bad_name: str) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    assert settings.uploads_dir is not None

    with TestClient(app) as client:
        resp = client.post(
            "/api/datasets/upload",
            files={"file": (bad_name, b"payload", "application/octet-stream")},
        )
    assert resp.status_code == 400
    assert list(settings.uploads_dir.iterdir()) == []


def test_upload_windows_drive_path_contained_in_uploads(tmp_path: Path) -> None:
    """python-multipart strips leading Windows drive prefixes (C:\\) before FastAPI sees filename."""
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    assert settings.uploads_dir is not None

    with TestClient(app) as client:
        resp = client.post(
            "/api/datasets/upload",
            files={"file": ("C:\\evil.osv", b"payload", "application/octet-stream")},
        )
    # Either rejected with 400 or strictly sanitized into uploads_dir (never escapes root).
    assert resp.status_code in {201, 400}
    if resp.status_code == 201:
        saved = Path(resp.json()["path"]).resolve()
        assert saved.parent == settings.uploads_dir.resolve()
        assert saved.name == "evil.osv"
    else:
        assert list(settings.uploads_dir.iterdir()) == []


def test_upload_rejects_empty_file(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    assert settings.uploads_dir is not None

    with TestClient(app) as client:
        resp = client.post(
            "/api/datasets/upload",
            files={"file": ("empty.OSV", b"", "application/octet-stream")},
        )
    assert resp.status_code == 400
    assert list(settings.uploads_dir.iterdir()) == []


def test_upload_rejects_oversized_and_cleans_part(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, upload_chunk_bytes=1024, max_upload_bytes=2048)
    app = create_app(settings)
    assert settings.uploads_dir is not None

    with TestClient(app) as client:
        resp = client.post(
            "/api/datasets/upload",
            files={"file": ("too_big.OSV", b"x" * 5000, "application/octet-stream")},
        )
    assert resp.status_code == 413
    assert list(settings.uploads_dir.iterdir()) == []


def test_osv_inspect_errors_and_mocked_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    assert settings.data_dir is not None
    clip = settings.data_dir / "DJI_20261125_TEST.OSV"
    clip.write_bytes(b"fake-osv-bytes")

    app = create_app(settings)
    with TestClient(app) as client:
        r_bad = client.post("/api/osv/inspect", json={"dataset_name": "../evil.osv"})
        assert r_bad.status_code == 400

        r_miss = client.post("/api/osv/inspect", json={"dataset_name": "missing.OSV"})
        assert r_miss.status_code == 404

        def _fake_probe(file_path: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
            assert file_path == clip.resolve()
            return {
                "file_name": file_path.name,
                "path": str(file_path),
                "size_bytes": clip.stat().st_size,
                "size_mb": 0.0,
                "duration_s": 30.5,
                "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
                "stream_count": 3,
                "video_fisheye_indices": [0, 1],
                "cam_meta_indices": [2],
                "cam_dbgi_indices": [],
                "cam_camd_indices": [],
                "thumbnail_indices": [],
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "video",
                        "codec_name": "hevc",
                        "codec_tag": "hvc1",
                        "handler_name": "VideoHandler",
                        "width": 3840,
                        "height": 3840,
                        "r_frame_rate": "30/1",
                        "nb_frames": 915,
                    },
                    {
                        "index": 1,
                        "codec_type": "video",
                        "codec_name": "hevc",
                        "codec_tag": "hvc1",
                        "handler_name": "VideoHandler",
                        "width": 3840,
                        "height": 3840,
                        "r_frame_rate": "30/1",
                        "nb_frames": 915,
                    },
                    {
                        "index": 2,
                        "codec_type": "data",
                        "codec_name": "bin_data",
                        "codec_tag": "djmd",
                        "handler_name": "CAM meta",
                    },
                ],
                "anomalies": [],
            }

        monkeypatch.setattr("d2m.api.app.probe_osv_file", _fake_probe)
        r_ok = client.post("/api/osv/inspect", json={"dataset_name": clip.name})
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["dataset_name"] == clip.name
        assert body["source"] == "data_dir"
        assert body["video_fisheye_indices"] == [0, 1]
        assert body["cam_meta_indices"] == [2]
        assert body["has_gps_or_meta"] is True
        assert body["duration_s"] == 30.5
        assert len(body["streams"]) == 3

        def _failing_probe(file_path: Path, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
            raise RuntimeError("ffprobe failed: invalid container")

        monkeypatch.setattr("d2m.api.app.probe_osv_file", _failing_probe)
        r_err = client.post("/api/osv/inspect", json={"dataset_name": clip.name})
        assert r_err.status_code == 422


def test_security_and_schema_helpers(tmp_path: Path) -> None:
    assert sanitize_filename("safe_clip-01.OSV") == "safe_clip-01.OSV"
    assert validate_osv_extension("Clip.osv") == "Clip.osv"
    resolved = resolve_safe_child(tmp_path, "nested/file.bin", allow_nested=True)
    assert resolved == (tmp_path / "nested" / "file.bin").resolve()

    with pytest.raises(PathSecurityError):
        validate_osv_extension("C:\\evil.osv")
    with pytest.raises(PathSecurityError):
        resolve_safe_child(tmp_path, "nested/../escape.bin", allow_nested=True)
    with pytest.raises(PathSecurityError):
        resolve_safe_child(tmp_path, "sub/file.bin", allow_nested=False)

    with pytest.raises(ValueError):
        reject_nan_json({"x": math.nan})
    with pytest.raises(ValueError):
        reject_nan_json({"x": math.inf})
    with pytest.raises(ValueError):
        StrictJSONResponse(content={"bad": float("nan")})

    with pytest.raises(ValueError):
        JobCreateRequest(dataset_name="a.OSV", slice_start_s=20.0, slice_end_s=10.0)

    viewer_req = ViewerRenderRequest(t_s=1.5, mode="balanced")
    assert viewer_req.fmt == "jpeg"
