"""Real .OSV extraction integration test (Layer 4, M1.P6.1)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from d2m.osv.schema import load_manifest

EXTRACT_DIR = Path(r"C:\d2m_cache\extracted\m1_slice_30s")


@pytest.mark.integration
def test_m1_slice_30s_extraction_artifacts_valid() -> None:
    manifest_path = EXTRACT_DIR / "manifest.json"
    if not manifest_path.exists():
        pytest.skip(f"Run osv-extract extract to create {EXTRACT_DIR} first.")

    manifest = load_manifest(manifest_path)
    assert manifest.selected_count > 0
    assert manifest.selected_count == len(manifest.keyframes)
    assert manifest.coords.frame == "ENU"
    assert manifest.coords.handedness == "right"
    assert manifest.imu_est_rate_hz is not None and manifest.imu_est_rate_hz > 3500.0

    # Confirm front/ and rear/ raw unstitched fisheye images exist and match
    front_files = sorted((EXTRACT_DIR / "front").glob("frame_*.jpg"))
    rear_files = sorted((EXTRACT_DIR / "rear").glob("frame_*.jpg"))
    assert len(front_files) == manifest.selected_count
    assert len(rear_files) == manifest.selected_count

    with Image.open(front_files[0]) as im:
        assert im.width == im.height, f"Expected raw square fisheye, got {im.size}"
        assert im.width >= 1024

    # Confirm high-rate IMU archive populated & unit norm
    imu = np.load(EXTRACT_DIR / "imu_highrate.npz")
    quats = imu["quats_wxyz"]
    assert quats.ndim == 2 and quats.shape[1] == 4 and len(quats) > 10000
    norms = np.linalg.norm(quats, axis=1)
    assert np.max(np.abs(norms - 1.0)) < 1e-5

    # Confirm telemetry timestamp delta matches ~29.97 fps (~33.37 ms)
    rows = list(csv.DictReader(open(EXTRACT_DIR / "telemetry.csv", encoding="utf-8")))
    assert len(rows) > 100
    t_us = np.array([int(r["t_us"]) for r in rows[:100]], dtype=np.float64)
    med_dt_ms = float(np.median(np.diff(t_us)) / 1000.0)
    assert abs(med_dt_ms - 33.367) < 1.0
