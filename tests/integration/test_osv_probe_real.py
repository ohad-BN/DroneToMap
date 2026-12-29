"""Real .OSV ffprobe integration tests (Layer 4, M0.P4.1)."""
from __future__ import annotations

import pytest

from d2m.bench.probe_osv import build_inventory
from d2m.config import D2MConfig


@pytest.mark.integration
def test_probe_all_real_osv_files() -> None:
    """Every recording in the data folder has two fisheye videos and flight metadata."""
    data_dir = D2MConfig.from_env().data_dir
    if not data_dir.is_dir() or not any(p.suffix.lower() == ".osv" for p in data_dir.iterdir()):
        pytest.skip(f"No .OSV recordings in {data_dir}; set D2M_DATA_DIR")
    inv = build_inventory(data_dir)
    assert inv["file_count"] >= 1
    for f in inv["files"]:
        assert len(f["video_fisheye_indices"]) == 2, f"Bad fisheye count in {f['file_name']}"
        assert len(f["cam_meta_indices"]) >= 1, f"Missing CAM meta in {f['file_name']}"
        assert f["anomalies"] == [], f"Unexpected anomalies in {f['file_name']}: {f['anomalies']}"
        assert f["duration_s"] is not None and f["duration_s"] > 40.0
