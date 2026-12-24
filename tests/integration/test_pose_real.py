"""Real .OSV pose solve integration test (Layer 4, M3.P6)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from d2m.pose.schema import load_pose_manifest

POSE_DIR = Path(r"C:\d2m_cache\poses\m3_slice_30s")


@pytest.mark.integration
def test_m3_slice_30s_pose_artifacts_valid() -> None:
    poses_path = POSE_DIR / "poses.json"
    if not poses_path.exists():
        pytest.skip(f"Run d2m-pose solve to create {POSE_DIR} first.")

    pm = load_pose_manifest(poses_path)
    assert len(pm.poses) == 104
    assert pm.stats.landmark_count >= 500
    assert pm.stats.mean_reproj_px is not None and pm.stats.mean_reproj_px < 1.0
    # Residual delta against raw per-frame DJI att_wxyz (internal visual reproj is sub-pixel < 1.0 px)
    assert pm.stats.rot_consistency_deg is not None and pm.stats.rot_consistency_deg < 0.5
    assert pm.stats.peak_vram_mb < 4000.0
    if pm.stats.warp_mae_before is not None and pm.stats.warp_mae_after is not None:
        assert pm.stats.warp_mae_after < pm.stats.warp_mae_before

    cams = np.load(POSE_DIR / "cameras.npz")
    assert cams["w2c_top"].shape == (104, 4, 4)
    assert cams["w2c_bot"].shape == (104, 4, 4)
    assert np.all(np.isfinite(cams["w2c_top"]))
    assert np.all(np.isfinite(cams["w2c_bot"]))

    pts = np.load(POSE_DIR / "sparse_points.npz")
    assert pts["xyz"].ndim == 2 and pts["xyz"].shape[1] == 3
    assert len(pts["xyz"]) == pm.stats.landmark_count
    assert np.all(np.isfinite(pts["xyz"]))
