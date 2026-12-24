"""Real .OSV ffprobe integration tests (Layer 4, M0.P4.1)."""
from __future__ import annotations

import pytest

from d2m.bench.probe_osv import build_inventory
from d2m.config import D2MConfig


@pytest.mark.integration
def test_probe_all_real_osv_files() -> None:
    cfg = D2MConfig.from_env()
    assert cfg.data_dir.is_dir(), f"Missing data dir: {cfg.data_dir}"
    inv = build_inventory(cfg.data_dir)
    assert inv["file_count"] == 3, f"Expected 3 .OSV files, found {inv['file_count']}"
    for f in inv["files"]:
        assert len(f["video_fisheye_indices"]) == 2, f"Bad fisheye count in {f['file_name']}"
        assert len(f["cam_meta_indices"]) >= 1, f"Missing CAM meta in {f['file_name']}"
        assert f["anomalies"] == [], f"Unexpected anomalies in {f['file_name']}: {f['anomalies']}"
        assert f["duration_s"] is not None and f["duration_s"] > 40.0
