"""Unit tests for d2m.bench.probe_osv and slice_spec.json (M0.P4)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from d2m.bench.probe_osv import parse_ffprobe_payload, render_inventory_markdown

SLICE_SPEC_PATH = Path(__file__).resolve().parents[2] / "src" / "d2m" / "bench" / "fixtures" / "slice_spec.json"


@pytest.mark.unit
def test_parse_ffprobe_payload_classifies_avata360_streams() -> None:
    payload = {
        "format": {"format_name": "mov,mp4", "duration": "283.9837", "size": "6317367766"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "hevc", "codec_tag_string": "hvc1", "width": 3840, "height": 3840, "nb_frames": "8511", "tags": {"handler_name": "VideoHandler"}},
            {"index": 1, "codec_type": "video", "codec_name": "hevc", "codec_tag_string": "hvc1", "width": 3840, "height": 3840, "nb_frames": "8511", "tags": {"handler_name": "VideoHandler"}},
            {"index": 2, "codec_type": "data", "codec_name": "unknown", "codec_tag_string": "djmd", "nb_frames": "8511", "tags": {"handler_name": "CAM meta"}},
            {"index": 3, "codec_type": "data", "codec_name": "unknown", "codec_tag_string": "djmd", "nb_frames": "8511", "tags": {"handler_name": "CAM meta"}},
            {"index": 4, "codec_type": "data", "codec_name": "unknown", "codec_tag_string": "dbgi", "nb_frames": "8511", "tags": {"handler_name": "CAM dbgi"}},
            {"index": 5, "codec_type": "data", "codec_name": "unknown", "codec_tag_string": "dbgi", "nb_frames": "8511", "tags": {"handler_name": "CAM dbgi"}},
            {"index": 6, "codec_type": "data", "codec_name": "unknown", "codec_tag_string": "camd", "nb_frames": "6", "tags": {"handler_name": "CAM camd"}},
            {"index": 7, "codec_type": "video", "codec_name": "mjpeg", "codec_tag_string": "[0][0][0][0]", "width": 960, "height": 540},
        ],
    }
    entry = parse_ffprobe_payload(Path("sample.OSV"), payload)
    assert entry["video_fisheye_indices"] == [0, 1]
    assert entry["cam_meta_indices"] == [2, 3]
    assert entry["cam_dbgi_indices"] == [4, 5]
    assert entry["cam_camd_indices"] == [6]
    assert entry["thumbnail_indices"] == [7]
    assert entry["anomalies"] == []

    md = render_inventory_markdown({"file_count": 1, "consistent_layout": True, "files": [entry]})
    assert "sample.OSV" in md
    assert "[0, 1]" in md


@pytest.mark.unit
def test_parse_ffprobe_payload_flags_missing_fisheye_stream() -> None:
    payload = {
        "format": {"duration": "10.0", "size": "1000"},
        "streams": [
            {"index": 0, "codec_type": "video", "codec_name": "hevc", "nb_frames": "300"},
        ],
    }
    entry = parse_ffprobe_payload(Path("broken.OSV"), payload)
    assert len(entry["anomalies"]) == 2


@pytest.mark.unit
def test_slice_spec_fixture_valid() -> None:
    spec = json.loads(SLICE_SPEC_PATH.read_text(encoding="utf-8"))
    assert spec["source_file"] == "DJI_20261125163318_0005_D.OSV"
    for key in ("quick_15s", "standard_30s"):
        sl = spec["slices"][key]
        assert sl["start_s"] >= 0.0
        assert sl["end_s"] > sl["start_s"]
        assert sl["duration_s"] == pytest.approx(sl["end_s"] - sl["start_s"])
